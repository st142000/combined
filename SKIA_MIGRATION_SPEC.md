# Pure Modern Google Skia (`skia-python`) Migration Specification
## Zero Backward Compatibility • Zero Pygame Paradigms • 100% Vector Precision

This specification provides the authoritative, uncompromising technical roadmap to completely purge **Pygame** (code, paradigms, mental models, and emulation shims) from the animation engine. The target is a **pure, modern, high-performance Google Skia (`skia-python`) and ModernGL architecture** built for studio-grade vector fidelity, subpixel floating-point precision, and 100% CPU multi-core rendering.

> [!CAUTION]
> **ZERO BACKWARD COMPATIBILITY DIRECTIVE**
> No legacy Pygame emulation shims, no duck-typed `Surface.blit` wrappers, no Pygame SDL keycode mocks, no integer quantization, and no intermediate raster surface allocations. All code must adopt modern Skia-native idioms directly.

---

## 1. Architectural Philosophy: The Skia Paradigm vs. The Pygame Anti-Pattern

Pygame is an immediate-mode 1990s integer-pixel SDL rasterizer. Skia is a modern floating-point 2D vector graphics pipeline (powering Google Chrome, Android, and Flutter). Mixing the two produces the worst of both worlds.

```
       LEGACY PYGAME ANTI-PATTERN                     MODERN GOOGLE SKIA PARADIGM
 ┌──────────────────────────────────────┐       ┌──────────────────────────────────────┐
 │  Allocate Temp Raster Surface        │       │  Direct Vector Canvas Drawing        │
 │  Surface((w, h), SRCALPHA)           │       │  canvas: skia.Canvas                 │
 │  - 8.3 MB RAM allocation per frame   │       │  - Zero allocation                   │
 └──────────────────┬───────────────────┘       └──────────────────┬───────────────────┘
                    ▼                                              ▼
 ┌──────────────────────────────────────┐       ┌──────────────────────────────────────┐
 │  Integer Pixel Quantization          │       │  Subpixel Floating-Point Coordinates │
 │  int(x), int(y), int(radius)         │       │  SkScalar (float32) Coverage AA      │
 │  - Causes 1px jitter & stair-steps   │       │  - Buttery-smooth motion & scaling   │
 └──────────────────┬───────────────────┘       └──────────────────┬───────────────────┘
                    ▼                                              ▼
 ┌──────────────────────────────────────┐       ┌──────────────────────────────────────┐
 │  Raster Rotozoom Resampling          │       │  Affine Transformation Matrix        │
 │  transform.rotozoom(surf, rot, sc)   │       │  canvas.save() -> translate/rotate   │
 │  - Blurring, memory copy, clipping   │       │  - Perfect vector preservation       │
 └──────────────────┬───────────────────┘       └──────────────────┬───────────────────┘
                    ▼                                              ▼
 ┌──────────────────────────────────────┐       ┌──────────────────────────────────────┐
 │  Surface-to-Surface Blit             │       │  Native Layer & Blend Modes          │
 │  screen.blit(surf, pos, flags)       │       │  canvas.saveLayerAlpha()             │
 │  - Heavy CPU memcpy overhead         │       │  paint.setBlendMode(BlendMode.kPlus) │
 └──────────────────────────────────────┘       └──────────────────────────────────────┘
```

### The 6 Golden Pillars of Pure Modern Skia:
1. **Direct Canvas Operations**: All drawing targets a single `skia.Canvas`. No intermediate raster surfaces for simple opacity, rotation, or glow effects.
2. **Subpixel Float Coordinates (`SkScalar`)**: All coordinates, dimensions, radii, and strokes are native 32-bit floats. Integer truncation (`int(x)`) is strictly forbidden.
3. **Canvas Affine Matrix Stack**: Transformations use `canvas.save()`, `canvas.translate()`, `canvas.rotate()`, `canvas.scale()`, and `canvas.restore()`. Raster rotozooming is eliminated.
4. **Native Layer Compositing**: Group transparency and isolated compositing use `canvas.saveLayerAlpha(bounds, alpha)` and `canvas.saveLayer(skia.SaveLayerRec(...))`.
5. **Vector Display Lists (`skia.Picture`)**: Reusable or static vector hierarchies are cached as resolution-independent `skia.Picture` objects via `skia.PictureRecorder`, not raster buffers.
6. **Native Analytical Filters & Shaders**: Glows use `skia.MaskFilter.MakeBlur()`, shadows use `skia.ImageFilters.DropShadow()`, and gradients use `skia.GradientShader` evaluated directly in SIMD/GPU.

---

## 2. Complete Deprecation & Removal Audit

The following legacy shims and Pygame remnants must be **permanently removed**:

### 2.1 Removals in `engine/core/surface.py`
- [ ] **Delete Pygame Mock Modules**:
  - `_DrawModule` (`draw.line`, `draw.rect`, `draw.circle`, etc.)
  - `_GfxDrawModule` (`gfxdraw.aacircle`, `gfxdraw.filled_polygon`, etc.)
  - `_SurfArrayModule` (`surfarray.array3d`, `surfarray.blit_array`, etc.)
  - `_ImageModule` (`image.load`, `image.frombuffer`, etc.)
  - `_MaskModule` and `_MaskObject`
  - `_TransformModule` (`transform.scale`, `transform.rotozoom`, `transform.flip`)
  - `PixelArray`
- [ ] **Delete Pygame Blend & Surface Constants**:
  - `SRCALPHA`, `BLEND_ADD`, `BLEND_RGBA_ADD`, `BLEND_RGB_ADD`, `BLEND_ALPHA_SDL2`
  - `BLEND_SUB`, `BLEND_RGBA_SUB`, `BLEND_MULT`, `BLEND_RGBA_MULT`, `BLEND_MIN`, `BLEND_MAX`
- [ ] **Delete Pygame Surface Compatibility Methods**:
  - `SkiaSurface.blit()` (replaced by `canvas.drawImage()` or direct canvas vector calls)
  - `SkiaSurface.convert_alpha()` and `SkiaSurface.convert()`
  - `SkiaSurface.get_rect()` (replaced by `skia.Rect` or float `Rect`)
  - `SkiaSurface.get_at()` and `SkiaSurface.set_at()`
  - `SkiaSurface.subsurface()`
  - `SkiaSurface.rotozoom()`
- [ ] **Delete Polymorphic Pygame Signatures**:
  - Remove `draw_line(color, p1, p2, width)` (standardize strictly to `draw_line(p1, p2, color, width)`)
  - Remove `draw_circle(color, center, radius)` (standardize strictly to `draw_circle(center, radius, color)`)

### 2.2 Removals in `engine/core/rect.py`
- [ ] **Remove Integer Quantization**:
  - Eliminate `int(round(self._x))` across all properties (`x`, `y`, `w`, `h`, `left`, `right`, `top`, `bottom`, `centerx`, `centery`, `topleft`, etc.).
  - Make all properties return and accept native `float`.
- [ ] **Deprecate Pygame Rect Protocol**:
  - Standardize on `skia.Rect` (or `skia.RRect` for rounded boxes) as the canonical internal bounding structure.

### 2.3 Removals in `engine/core/font.py`
- [ ] **Delete `RenderResult(tuple)`**:
  - Remove the tuple hack `(surface, rect)` designed to emulate Pygame's `surf, rect = font.render(...)`.
- [ ] **Deprecate Intermediate Surface Rendering**:
  - Deprecate `font.render()` allocating temporary `SkiaSurface` objects.
  - Standardize typography strictly on `font.draw_to_canvas(canvas, text, pos, ...)` and direct `skia.drawString()` / `skia.TextBlob` / `skia.paragraph`.

### 2.4 Removals in `engine/core/window.py` & `engine/__init__.py`
- [ ] **Delete Pygame Event & Window Mocks**:
  - Remove fake SDL event constants: `QUIT`, `KEYDOWN`, `KEYUP`, `MOUSEMOTION`, `MOUSEBUTTONDOWN`, `VIDEORESIZE`.
  - Remove fake key constants: `K_SPACE`, `K_ESCAPE`, `K_RETURN`, `K_a`..`K_z`, `KMOD_*`.
  - Remove Pygame module shims: `display`, `event`, `mouse`, `key`, `Clock`, `time_module`, `mixer`, `freetype`.
- [ ] **Purge Root Re-Exports in `engine/__init__.py`**:
  - Remove all Pygame compatibility aliases (`Surface`, `Rect`, `draw`, `gfxdraw`, `transform`, `display`, etc.).

---

## 3. Pure Modern Skia Architecture Reference

### 3.1 The Modern `SkiaSurface` & Canvas Wrapper
A lean, zero-overhead wrapper over `skia.Surface` and `skia.Canvas`:

```python
import skia
import numpy as np
from typing import Tuple, Optional, Any, Union

class SkiaSurface:
    """
    High-performance Google Skia CPU Raster Surface and Vector Canvas.
    100% vector-first architecture with subpixel coverage antialiasing.
    """
    def __init__(self, width: int, height: int, transparent: bool = True):
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.transparent = transparent

        info = skia.ImageInfo.Make(
            self.width, 
            self.height, 
            skia.ColorType.kRGBA_8888_ColorType, 
            skia.AlphaType.kPremul_AlphaType
        )
        self.surface = skia.Surface.MakeRaster(info)
        if self.surface is None:
            self.surface = skia.Surface(self.width, self.height)
        self.canvas: skia.Canvas = self.surface.getCanvas()

        if self.transparent:
            self.canvas.clear(skia.Color(0, 0, 0, 0))
        else:
            self.canvas.clear(skia.Color(22, 26, 38, 255))

    @property
    def image(self) -> skia.Image:
        """Returns an immutable read-only Skia image snapshot."""
        return self.surface.makeImageSnapshot()

    def clear(self, color: Any = (0, 0, 0, 0)) -> None:
        """Clears the canvas with a solid or transparent color."""
        self.canvas.clear(_parse_color(color))

    # ── Vector Drawing Primitives (Direct Canvas Dispatch) ──

    def draw_line(self, p1: Tuple[float, float], p2: Tuple[float, float],
                  color: Any = (255, 255, 255), width: float = 1.0, alpha: float = 1.0) -> None:
        paint = skia.Paint(
            Color=_parse_color(color, alpha),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.5, float(width)),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        )
        self.canvas.drawLine(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), paint)

    def draw_circle(self, center: Tuple[float, float], radius: float,
                    color: Any = (255, 255, 255), width: float = 0.0, alpha: float = 1.0) -> None:
        style = skia.Paint.kFill_Style if width <= 0 else skia.Paint.kStroke_Style
        paint = skia.Paint(
            Color=_parse_color(color, alpha),
            Style=style,
            StrokeWidth=float(width) if width > 0 else 0.0,
            AntiAlias=True,
        )
        self.canvas.drawCircle(float(center[0]), float(center[1]), max(0.1, float(radius)), paint)

    def draw_rect(self, rect: Union[skia.Rect, Tuple[float, float, float, float]],
                  color: Any = (255, 255, 255), width: float = 0.0,
                  radius: float = 0.0, alpha: float = 1.0) -> None:
        sk_rect = rect if isinstance(rect, skia.Rect) else skia.Rect.MakeXYWH(float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        style = skia.Paint.kFill_Style if width <= 0 else skia.Paint.kStroke_Style
        paint = skia.Paint(
            Color=_parse_color(color, alpha),
            Style=style,
            StrokeWidth=float(width) if width > 0 else 0.0,
            AntiAlias=True,
        )
        if radius > 0.0:
            self.canvas.drawRoundRect(sk_rect, float(radius), float(radius), paint)
        else:
            self.canvas.drawRect(sk_rect, paint)

    # ── Zero-Copy Stream Export ──

    def to_bytes(self) -> bytes:
        """Pipes raw RGBA C++ frame memory directly into FFmpeg with zero copy."""
        return bytes(self.surface.makeImageSnapshot().tobytes())

    def to_numpy(self) -> np.ndarray:
        """Exports canvas to zero-copy (H, W, 4) uint8 NumPy array."""
        return self.surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
```

---

### 3.2 Subpixel Floating-Point `Rect`
Replace Pygame's integer rect with a float-native geometric primitive that interoperates seamlessly with `skia.Rect`:

```python
import skia
from typing import Tuple, Union

class Rect:
    """Subpixel axis-aligned floating-point bounding box."""
    __slots__ = ('_x', '_y', '_w', '_h')

    def __init__(self, x: float = 0.0, y: float = 0.0, w: float = 0.0, h: float = 0.0):
        self._x = float(x)
        self._y = float(y)
        self._w = max(0.0, float(w))
        self._h = max(0.0, float(h))

    @property
    def x(self) -> float: return self._x
    @x.setter
    def x(self, val: float): self._x = float(val)

    @property
    def y(self) -> float: return self._y
    @y.setter
    def y(self, val: float): self._y = float(val)

    @property
    def width(self) -> float: return self._w
    @width.setter
    def width(self, val: float): self._w = max(0.0, float(val))

    @property
    def height(self) -> float: return self._h
    @height.setter
    def height(self, val: float): self._h = max(0.0, float(val))

    # Float positional anchors
    @property
    def left(self) -> float: return self._x
    @property
    def right(self) -> float: return self._x + self._w
    @property
    def top(self) -> float: return self._y
    @property
    def bottom(self) -> float: return self._y + self._h
    @property
    def center(self) -> Tuple[float, float]: return (self._x + self._w * 0.5, self._y + self._h * 0.5)

    def to_skia(self) -> skia.Rect:
        """Converts to native Skia floating-point Rect."""
        return skia.Rect.MakeXYWH(self._x, self._y, self._w, self._h)

    @classmethod
    def from_skia(cls, r: skia.Rect) -> 'Rect':
        return cls(r.x(), r.y(), r.width(), r.height())
```

---

### 3.3 Direct Vector Typography (Zero Temp Surfaces)
Text rendering writes directly to the target canvas with subpixel font metrics:

```python
class SkiaFont:
    def draw_to_canvas(
        self,
        canvas: skia.Canvas,
        text: str,
        pos: Tuple[float, float],
        color: Any = (255, 255, 255),
        anchor: str = "topleft",
        alpha: float = 1.0,
        shadow: bool = False,
        shadow_offset: Tuple[float, float] = (2.0, 2.0),
        shadow_color: Any = (0, 0, 0),
        shadow_alpha: float = 0.5,
    ) -> skia.Rect:
        """
        Draws text directly onto the canvas with subpixel anti-aliasing and anchor alignment.
        Zero intermediate surface allocations.
        """
        lines = str(text).split("\n")
        metrics = self.skia_font.getMetrics()
        line_h = -metrics.fAscent + metrics.fDescent
        
        # Measure total block dimensions
        widths = [self.skia_font.measureText(line) for line in lines]
        total_w = max(widths) if widths else 0.0
        total_h = len(lines) * line_h

        # Compute anchored baseline origin (x, y)
        bx, by = float(pos[0]), float(pos[1])
        if "center" in anchor: bx -= total_w * 0.5
        elif "right" in anchor: bx -= total_w

        if "center" in anchor or "middle" in anchor: by -= total_h * 0.5
        elif "bottom" in anchor: by -= total_h

        curr_y = by - metrics.fAscent

        # 1. Drop shadow pass
        if shadow and shadow_alpha > 0:
            shadow_paint = skia.Paint(
                Color=_parse_color(shadow_color, alpha * shadow_alpha),
                AntiAlias=True
            )
            for i, line in enumerate(lines):
                canvas.drawString(line, bx + shadow_offset[0], curr_y + i * line_h + shadow_offset[1],
                                  self.skia_font, shadow_paint)

        # 2. Main text pass
        text_paint = skia.Paint(
            Color=_parse_color(color, alpha),
            AntiAlias=True
        )
        for i, line in enumerate(lines):
            canvas.drawString(line, bx, curr_y + i * line_h, self.skia_font, text_paint)

        return skia.Rect.MakeXYWH(bx, by, total_w, total_h)
```

---

### 3.4 Vector Asset Display Lists (`skia.Picture`)
Instead of rasterizing procedural assets (rockets, vehicles, monitors) into intermediate surfaces, assets are recorded once as a vector display list and replayed at any scale:

```python
class ProceduralAsset:
    """Pre-recorded resolution-independent vector display list."""
    def __init__(self):
        self._picture: Optional[skia.Picture] = None

    def build_vector_tree(self):
        recorder = skia.PictureRecorder()
        canvas = recorder.beginRecording(skia.Rect.MakeWH(400.0, 600.0))
        
        # Draw all complex shapes, paths, gradients once
        paint = skia.Paint(Color=skia.Color(0, 200, 255), AntiAlias=True)
        canvas.drawCircle(200.0, 300.0, 150.0, paint)
        
        self._picture = recorder.finishRecordingAsPicture()

    def draw(self, canvas: skia.Canvas, x: float, y: float, scale: float = 1.0, rotation: float = 0.0):
        if self._picture is None:
            self.build_vector_tree()

        canvas.save()
        canvas.translate(float(x), float(y))
        if rotation != 0.0:
            canvas.rotate(float(rotation))
        if scale != 1.0:
            canvas.scale(float(scale), float(scale))
            
        canvas.drawPicture(self._picture)
        canvas.restore()
```

---

### 3.5 Group Compositing via `saveLayerAlpha`
When fading a group of overlapping objects, never allocate an intermediate surface:

```python
# Group Opacity without Intermediate Surface
eff_alpha = int(clamp01(opacity) * 255)
layer_bounds = skia.Rect.MakeXYWH(x, y, w, h)

canvas.saveLayerAlpha(layer_bounds, eff_alpha)
# Draw all child objects at 100% opacity — internal overlaps stay clean!
child1.draw(canvas)
child2.draw(canvas)
canvas.restore()
```

---

### 3.6 Analytical Vector Glows and Shaders
Replace concentric circle drawing loops with native analytical blur masks:

```python
# Instant analytical neon glow in 1 draw call:
glow_paint = skia.Paint(
    Color=_parse_color(glow_color, alpha * 0.4),
    Style=skia.Paint.kStroke_Style,
    StrokeWidth=stroke_width * 1.8,
    AntiAlias=True,
    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur_sigma)
)
canvas.drawPath(path, glow_paint)

# Core sharp stroke:
core_paint = skia.Paint(
    Color=_parse_color(stroke_color, alpha),
    Style=skia.Paint.kStroke_Style,
    StrokeWidth=stroke_width,
    AntiAlias=True
)
canvas.drawPath(path, core_paint)
```

---

## 4. File-by-File Refactoring Guide

### 4.1 `engine/core/surface.py`
1. Remove all Pygame mock modules (`_DrawModule`, `_GfxDrawModule`, `_TransformModule`, `PixelArray`, etc.).
2. Remove Pygame blend constants (`SRCALPHA`, `BLEND_*`).
3. Remove `blit()`, `convert_alpha()`, `convert()`, `get_rect()`, `subsurface()`.
4. Keep only native `canvas` primitives, `to_bytes()`, `to_numpy()`, `from_numpy()`, `from_file()`, and `save()`.

### 4.2 `engine/core/rect.py`
1. Rewrite to pure `float` coordinates (no `int(round())`).
2. Add `.to_skia() -> skia.Rect` and `.from_skia(sk_rect)`.
3. Provide float anchors (`center`, `topleft`, `midtop`, etc.).

### 4.3 `engine/core/font.py`
1. Remove `RenderResult` tuple subclass.
2. Standardize `SkiaFont.draw_to_canvas()` as the primary rendering method.
3. Replace calls to `font.render()` across the engine with `draw_to_canvas()`.

### 4.4 `engine/core/window.py`
1. Remove Pygame event mocks (`QUIT`, `KEYDOWN`, `KEYUP`, `MOUSEMOTION`, etc.) and key constants (`K_SPACE`, `K_ESCAPE`).
2. Provide a clean, modern GLFW / PyQt6 window wrapper driven by standard callbacks and delta time (`dt`).

### 4.5 `engine/__init__.py`
1. Purge all Pygame symbols (`Surface`, `Rect`, `draw`, `gfxdraw`, `transform`, `display`, `event`, etc.).
2. Re-export modern classes: `GameScene`, `SkiaSurface`, `Rect`, `SkiaFont`, `Camera2D`, `MObject`, `render_scene`.

### 4.6 `engine/assets/vehicles.py`, `classroom.py`, `electronics.py`
1. Remove `rocket_surf = Surface((surf_w, surf_h), SRCALPHA)`.
2. Draw directly onto the incoming `canvas` using `canvas.save()`, `canvas.translate(x, y)`, `canvas.scale(scale, scale)`, and `canvas.restore()`.
3. Cache complex static paths into `skia.Picture`.

### 4.7 `engine/geometry/three_d/text.py`
1. Remove the allocation of `text_surf = font.render(...)` and `tile = SkiaSurface(...)`.
2. Project 3D position to 2D screen coordinates, apply `canvas.save()`, `canvas.translate(sx, sy)`, and draw background card and text directly to `canvas`.

### 4.8 `engine/environment/backgrounds.py`
1. Remove `_make_gradient_surface()` (allocating 1080p surfaces for gradients).
2. Render gradients directly onto `canvas` using `skia.GradientShader.MakeLinear()` or `MakeRadial()` with `canvas.drawPaint(paint)`.

---

## 5. Migration Execution Checklist

Follow these sequential gates to complete the transition:

### Gate 1: Pure Float Geometry & Core Purge
- [x] Refactor `engine/core/rect.py` to pure `float` precision.
- [x] Strip Pygame mock modules and blend constants from `engine/core/surface.py`.
- [x] Remove `RenderResult` tuple from `engine/core/font.py`.
- [x] Remove Pygame re-exports from `engine/__init__.py`.

### Gate 2: Procedural Assets & 3D Billboard Text
- [x] Refactor `engine/assets/vehicles.py` to eliminate intermediate surfaces.
- [x] Refactor `engine/assets/classroom.py` and `electronics.py`.
- [x] Refactor `engine/geometry/three_d/text.py` to draw directly to `canvas`.

### Gate 3: Backgrounds & UI Components
- [x] Refactor `engine/environment/backgrounds.py` to draw shaders directly via `canvas.drawPaint()`.
- [x] Refactor `engine/ui/cards.py` (`render_sdf_card`) to draw directly to `canvas` without creating intermediate surfaces.

### Gate 4: Scene & Script Codemod
- [x] Run an automated codemod across `videos/`, `scripts/`, and `thumbnails/`:
  - Replace `import pygame` with `from engine import GameScene, render_scene`.
  - Replace `pygame.draw.*` with native `self.draw_*` or `self.canvas.draw*`.
  - Replace `pygame.Rect` with `Rect`.
  - Replace `pygame.Surface` allocations with native vector drawing.

### Gate 5: Enforcement & Final Verification
- [x] Add runtime invariant check in `GameScene.__init__` and `render_scene`:
  ```python
  assert "pygame" not in sys.modules, "FATAL: Foreign Pygame engine detected in runtime!"
  ```
- [x] Execute test suite:
  ```powershell
  python test.py --test
  ```
- [x] Uninstall Pygame from the environment:
  ```powershell
  pip uninstall pygame -y
  ```
- [x] Confirm all test scenes, thumbnails, and preview players execute with **zero errors**.
