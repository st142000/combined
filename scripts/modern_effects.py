
import math
import random

from typing import Tuple, Optional, Union

# Import base classes from pygame_scene
# Assuming pygame_scene is in the same directory or python path
from engine import Animation, MObject, MText, Easing

# ═══════════════════════════════════════════════════════════════════════
# TEXT EFFECTS
# ═══════════════════════════════════════════════════════════════════════

class Typewriter(Animation):
    """
    Reveals text character by character, optionally with a blinking cursor.
    """
    def __init__(self, target: MText, duration: float = 2.0, 
                 cursor_char: str = "_", cursor_blink_speed: float = 0.5, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.full_text = target.text
        self.cursor_char = cursor_char
        self.cursor_blink_speed = cursor_blink_speed
        self._elapsed = 0.0

    def start(self):
        self.full_text = self.target.text
        self.target._revealed_chars = 0
        self.target.visible = True
        self.target.opacity = 255
        self._elapsed = 0.0

    def interpolate(self, t: float):
        # Calculate how many chars to show
        num_chars = len(self.full_text)
        count = int(num_chars * t)
        
        self.target._revealed_chars = count
        
        # Handle Cursor
        # We can't easily append a cursor to MText without modifying MText internal string repeatedly,
        # which might be slow or mess up word wrapping. 
        # Instead, we just ensure _revealed_chars controls the main text.
        # If we really want a cursor, we might need a separate MText object or 
        # logic in MText.draw to render a cursor.
        # For this implementation, let's keep it simple: strict reveal.
        pass


class FadeInSlide(Animation):
    """
    Fades in while sliding from a direction.
    """
    def __init__(self, target: MObject, direction: str = "up", distance: float = 50, **kwargs):
        super().__init__(target, **kwargs)
        self.direction = direction
        self.distance = distance
        self.final_pos = (0, 0)
        self.start_pos = (0, 0)

    def start(self):
        self.final_pos = (self.target.x, self.target.y)
        dx, dy = 0, 0
        if self.direction == "up":
            dy = self.distance
        elif self.direction == "down":
            dy = -self.distance
        elif self.direction == "left":
            dx = self.distance
        elif self.direction == "right":
            dx = -self.distance
            
        self.start_pos = (self.final_pos[0] + dx, self.final_pos[1] + dy)
        self.target.x, self.target.y = self.start_pos
        self.target.opacity = 0
        self.target.visible = True

    def interpolate(self, t: float):
        self.target.opacity = int(255 * t)
        self.target.x = self.start_pos[0] + (self.final_pos[0] - self.start_pos[0]) * t
        self.target.y = self.start_pos[1] + (self.final_pos[1] - self.start_pos[1]) * t


class GlitchText(Animation):
    """
    Randomly replaces characters with gibberish before resolving to the correct character.
    """
    def __init__(self, target: MText, duration: float = 1.0, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.final_text = target.text
        self.chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*"

    def start(self):
        self.final_text = self.target.text
        self.target.visible = True

    def interpolate(self, t: float):
        # t goes 0 -> 1
        # Number of resolved characters
        num_chars = len(self.final_text)
        resolved_count = int(num_chars * t)
        
        current_str = list(self.final_text)
        
        # Scramble the unresolved part
        for i in range(resolved_count, num_chars):
             current_str[i] = random.choice(self.chars)
             
        # Create a temporary string for display
        # We have to be careful not to overwrite the 'source of truth' permanently if we want to reset
        # But MText.text is the source. 
        # So we update MText.text, but we must restore it at the end.
        self.target._text = "".join(current_str)
        
    def finish(self):
        self.target.text = self.final_text


# ═══════════════════════════════════════════════════════════════════════
# SHAPE / OBJECT EFFECTS
# ═══════════════════════════════════════════════════════════════════════

class Pulse(Animation):
    """
    Scales text/object up and then back to original size.
    """
    def __init__(self, target: MObject, scale_factor: float = 1.2, duration: float = 0.5, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.scale_factor = scale_factor
        self.orig_scale = 1.0

    def start(self):
        self.orig_scale = self.target.scale

    def interpolate(self, t: float):
        # Sine wave 0 -> 1 -> 0
        # sin(pi * t)
        s = math.sin(math.pi * t)
        self.target.scale = self.orig_scale * (1 + (self.scale_factor - 1) * s)
        
    def finish(self):
        self.target.scale = self.orig_scale


class Wiggle(Animation):
    """
    Rotates back and forth rapidly.
    """
    def __init__(self, target: MObject, angle: float = 5.0, wiggles: int = 3, duration: float = 0.5, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.angle = angle
        self.wiggles = wiggles
        self.orig_rot = 0.0

    def start(self):
        self.orig_rot = self.target.rotation

    def interpolate(self, t: float):
        # sin(t * wiggles * 2pi) * decay?
        # Let's just do simple sine
        decay = (1 - t) # dampen wiggle at end
        val = math.sin(t * self.wiggles * 2 * math.pi) * self.angle * decay
        self.target.rotation = self.orig_rot + val

    def finish(self):
        self.target.rotation = self.orig_rot


class Shake(Animation):
    """
    Jitters position randomly.
    """
    def __init__(self, target: MObject, intensity: float = 10.0, duration: float = 0.5, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.intensity = intensity
        self.orig_pos = (0, 0)

    def start(self):
        self.orig_pos = (self.target.x, self.target.y)

    def interpolate(self, t: float):
        decay = (1 - t)
        dx = (random.random() - 0.5) * 2 * self.intensity * decay
        dy = (random.random() - 0.5) * 2 * self.intensity * decay
        self.target.x = self.orig_pos[0] + dx
        self.target.y = self.orig_pos[1] + dy

    def finish(self):
        self.target.x, self.target.y = self.orig_pos


class Flash(Animation):
    """
    Flashes opacity or color.
    """
    def __init__(self, target: MObject, duration: float = 0.2, count: int = 1, **kwargs):
        super().__init__(target, duration, **kwargs)
        self.count = count

    def interpolate(self, t: float):
        # Triangle wave 0 -> 1 -> 0 repeated count times
        cycle = t * self.count
        # fractional part
        frac = cycle - int(cycle)
        # 0->1->0 in fractional part?
        # No, let's just do sine squared for smooth Flash
        val = math.sin(cycle * math.pi)**2
        # Modify opacity?
        # Assuming object is visible
        self.target.opacity = int(255 * val)
        
    def finish(self):
        self.target.opacity = 255


# ═══════════════════════════════════════════════════════════════════════
# TRANSITIONS
# ═══════════════════════════════════════════════════════════════════════

class ZoomInBounce(Animation):
    """
    Scales up from 0 to 1 with a bouncy overshoot.
    """
    def __init__(self, target: MObject, **kwargs):
        super().__init__(target, ease="back_out", **kwargs)

    def start(self):
        self.target.scale = 0
        self.target.visible = True
        self.target.opacity = 255
        
    def interpolate(self, t: float):
        self.target.scale = t 


class SlideOut(Animation):
    """
    Moves object off screen in direction.
    """
    def __init__(self, target: MObject, direction: str = "down", distance: float = 1000, **kwargs):
        super().__init__(target, **kwargs)
        self.direction = direction
        self.distance = distance
        self.orig_pos = (0, 0)

    def start(self):
        self.orig_pos = (self.target.x, self.target.y)

    def interpolate(self, t: float):
        dx, dy = 0, 0
        if self.direction == "up":
            dy = -self.distance * t
        elif self.direction == "down":
            dy = self.distance * t
        elif self.direction == "left":
            dx = -self.distance * t
        elif self.direction == "right":
            dx = self.distance * t
            
        self.target.x = self.orig_pos[0] + dx
        self.target.y = self.orig_pos[1] + dy
        self.target.opacity = int(255 * (1 - t)) # Fade out too


# ═══════════════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════════════

class Wait(Animation):
    """
    Does nothing for duration. Useful for sequencing.
    """
    def __init__(self, duration: float = 1.0, **kwargs):
        # We pass a dummy target if needed, or None
        # Animation expects a target, so we can just pass anything or mock it
        # But Animation base class stores target.
        # We'll allow target to be None in this specific subclass if we handle it.
        # However, to be safe with base init:
        class Dummy: pass
        super().__init__(Dummy(), duration, **kwargs)

    def interpolate(self, t: float):
        pass
