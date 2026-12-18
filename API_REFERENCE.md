# Custom Skia-Python Video & Animation Engine — API Reference

A concise, high-signal API reference for the custom Google Skia & ModernGL-based video and animation engine. Built for 100% CPU multi-core rendering, 100% commercially permissive licensing (BSD/MIT/Apache), subpixel antialiasing, and rapid, zero-ambiguity comprehension by developers and AI models.

> [!TIP]
> **Need to create a new scene, operate the engine, or brief an AI?**
> * Refer to [`INSTRUCTIONS.md`](file:///INSTRUCTIONS.md) for the universal developer playbook, CLI command center, and Visual Director handbook.
> * Refer to [`SCENE_SPEC.md`](file:///SCENE_SPEC.md) for the standardized **Scene Brief Template**, **Canonical Golden Skeletons** (16:9 Landscape & 9:16 Shorts), and the **AI Quality Checklist**.

---

## 1. Architecture & Coordinate System Contract

### 1.1 Coordinate Systems (`engine/constants.py`)
The engine operates on a strict separation between **World Space** and **Screen Space**:

- **World Space (Logical Coordinates)**:
  - Default landscape: $1920 \times 1080$, origin $\text{ORIGIN} = (0.0, 0.0, 0.0)$ at screen center.
  - Shorts / Mobile portrait: $1080 \times 1920$, origin $(0, 0)$ at screen center (X: $[-540, 540]$, Y: $[-960, 960]$).
  - All scene objects, math formulas, graphs, physics bodies, and characters live in logical World Space.
  - Converted to screen pixels using `Camera2D.transform(wx, wy)` and `Camera2D.scale(size)`.
- **Screen Space (Pixel Coordinates)**:
  - Top-left corner is $(0, 0)$, bottom-right is $(\text{width}, \text{height})$.
  - Used for full-screen UI overlays, dialogue HUDs, vignettes, and direct canvas blitting.

```python
from engine.constants import LOGICAL_W, LOGICAL_H, ORIGIN
```

---

### 1.2 The Master Scaling Matrix (CRITICAL RULE)

> [!CAUTION]
> **THE #1 FATAL MISTAKE IS DOUBLE-SCALING FONTS AND POSITIONS.**
> `self.get_font()` and `self.layout.rect()` ALREADY apply resolution scaling internally!
> Passing `int(size * sc)` to `get_font()` or multiplying `rect.x * sc` causes **Double Scaling** ($\text{value} \times sc^2$). In DEV preview mode ($sc \approx 0.44$), this squashes text down to 2–5 pixels!

#### The Resolution Scale Formula & Logical Invariance Architecture
```python
# Canonical logical coordinates (100% resolution invariant across SD, HD, FHD, 2K, 4K, and Shorts):
self.W, self.H       # Canonical logical dimensions: 1920x1080 (landscape) or 1080x1920 (portrait/shorts)
self.CX, self.CY     # Canonical logical center: (self.W / 2.0, self.H / 2.0) -> (960.0, 540.0) or (540.0, 960.0)
self.scale, self.sc  # Resolution scaling factor relative to 1080p (1.0 at FHD, 1.333 at 2K, 2.0 at 4K, 0.667 at HD)
self.pixel_w, self.pixel_h # Physical canvas buffer dimensions in pixels (e.g. 2560x1440 at 2K)
```

#### Master Scaling Matrix: Which Elements Need `sc` and Which Do NOT

| Engine Element / Class | Needs Resolution `sc`? | Recommended Modern Usage (Flawless Scaling) | Legacy Manual Usage | Underlying Engine Reason |
| :--- | :---: | :--- | :--- | :--- |
| **Fonts (`self.get_font`)** | ❌ **NEVER** | `self.get_font("Inter_24pt-Bold.ttf", 44)` | *(Same)* | `get_font` internally runs `max(4, round(size * self.scale))` with LRU caching. Pre-multiplying causes double scaling. |
| **Cards & Panels** | 🌟 **AUTO** | `self.draw_card(rect=(x, y, w, h), border_radius=16, border_width=2)` | `draw.rect(surf, col, ..., border_radius=int(16*sc))` | `draw_card` auto-scales dimensions, border thickness, and corner radius with zero pixel collapse at SD. |
| **Pills & Badges** | 🌟 **AUTO** | `self.draw_pill(text="Tag", font=self.font_badge, rect=(x, y, w, h))` | `badge_surf = Surface(...)` + `int(...*sc)` | `draw_pill` auto-centers text, auto-scales padding, border width, and rounded corners across all resolutions. |
| **Screen Space Primitives** | 🌟 **AUTO** | `self.draw_line_logical(surf, col, p1, p2, width=2)`<br>`self.draw_rect_logical(surf, col, rect, width=2)`<br>`self.draw_circle_logical(surf, col, center, radius)` | `draw.line(..., max(1, int(2*sc)))`<br>`self.s(val)` converter | Logical helpers accept 1080p logical coordinates and auto-scale thickness with `max(1, ...)` guardrails. |
| **Text Placement** | 🌟 **AUTO** | `self.draw_text_logical(surf, font, text, pos=(x, y), anchor="topleft")` | `surf.blit(t_surf, (int(x*sc), int(y*sc)))` | Anchors text cleanly at scaled coordinates without manual tuple math. |
| **Scalar / Point Math** | 🛠️ **HELPER** | `val = self.s(48)`<br>`pt = self.sp(x, y)`<br>`rect = self.srect(x, y, w, h)` | `int(48 * sc)`<br>`(int(x * sc), int(y * sc))` | `self.s()` guarantees positive values never collapse to 0px on SD (480p), preventing invisible borders. |
| **Typesetting (`Formula`, `TypstDocument`)** | ❌ **NEVER on `font_size`** | `Formula("E = m c^2", font_size=56)` | `Formula("E = m c^2", font_size=56)` | `font_size` sets vector path scale from Typst points. Camera projects and scales in World Space. |
| **World Space MObjects (`Circle2D`, `Rect2D`, `Axes`)** | ❌ **NEVER** | `Circle2D(radius=80, x=0, y=0)` | `Circle2D(radius=80, x=0, y=0)` | Objects live in World Space ($1920 \times 1080$). The camera projects and scales them automatically. |
| **SceneLayout Rectangles (`self.layout.rect`)** | ❌ **NEVER on output** | `rect = self.layout.rect("card", default=(100, 200, 600, 400))`<br>`self.draw_card(rect=rect)` | `screen.blit(surf, rect.topleft)` | `self.layout.rect()` returns a `Rect` whose coordinates and dimensions are **already converted to screen pixels**. `to_screen_rect()` preserves it safely. |
| **SceneLayout Positions (`self.layout.pos`, `self.layout.asset`)** | ❌ **NEVER on output** | `pos = self.layout.pos("anchor", default=(960, 540))`<br>`draw_obj(pos[0], pos[1])` | `draw_obj(pos[0], pos[1])` | Returned `(x, y)` tuple is already translated into screen pixels. |
| **Procedural Assets in Screen Space (`camera=False`)** | ✅ **YES (pass `scale=val * sc`)** | `self.assets.draw_rocket(x, y, scale=2.2 * sc, camera=False)` | *(Same)* | When `camera=False`, the asset bypasses camera projection and must receive `* sc`. |
| **Procedural Assets in World Space (`camera=True`)** | ❌ **NO (pass `scale=val`)** | `self.assets.draw_rocket(wx, wy, scale=2.2, camera=True)` | *(Same)* | Camera projects and scales the asset automatically. |
| **Characters (`PuppetCharacter`)** | ❌ **NEVER on `scale_factor`** | `char = PuppetCharacter(scale_factor=230)` | *(Same)* | `scale_factor` sets logical baseline height in World Space. Pre-multiplying breaks character proportions. |
| **Backgrounds (`MathGridBackground`, `StarField`)** | ✅ **YES** | `MathGridBackground(width=self.W, height=self.H, scale=sc)` | *(Same)* | Grid cell sizes and vignettes must match screen pixel canvas. |
| **UI Widgets (`UIRenderer`)** | 🌟 **AUTO** | `self.ui.draw_definition_box(text)` *(auto-inherits scale)* | `self.ui.draw_definition_box(text, scale=sc)` | Defaults `scale=None` to `self.scene.scale` automatically. |
| **Code Blocks (`CodeBlock`)** | 🌟 **AUTO** | `block = CodeBlock(code, font_size=22)`<br>`block.get_rect(center=(960, 540))`<br>`block.draw(self.screen)` | `block.scale = sc` | Author at 1080p logical coordinates (`font_size=22`, `pos=(960, 540)`). Automatically detects `target.scene.scale` and performs subpixel affine projection cleanly across SD, HD, FHD, 2K, and 4K with zero cropping. |

---

## 2. Core Engine & Scene Management (`engine.scene.scene`)

### 2.1 The `GameScene` Base Class

Every animation script subclasses `GameScene`.

```python
class GameScene:
    def __init__(self, width: int = 1920, height: int = 1080, fps: int = 30, supersample: float = 1.0):
        self.W: int, self.H: int          # Canonical logical coordinates (1920x1080 landscape, 1080x1920 shorts)
        self.CX: float, self.CY: float    # Canonical logical center (960.0, 540.0) or (540.0, 960.0)
        self.pixel_w: int, self.pixel_h: int # Physical render buffer pixels (e.g. 2560x1440 at 2K)
        self.scale: float                 # Resolution scale relative to 1080p (matches camera.zoom)
        self.sc: float                    # Convenience alias for self.scale
        self.camera: Camera2D             # World-to-screen projection camera
        self.layout: SceneLayout          # Persistent layout store (Visual Director)
        self.screen: Surface          # Main rendering canvas
        self.bg_color: Tuple[int, int, int] # Background clear color

    def setup(self) -> None:
        """One-time initialization. Setup backgrounds, fonts, mobjects, and formulas."""

    def draw(self, frame: int) -> None:
        """PURE STATELESS FRAME RENDERER. Computes visual state strictly as a function of frame index."""

    def update_frame(self, f: int) -> None:
        """Convenience alias for draw(self, frame)."""

    def clear(self) -> None:
        """Clears screen to self.bg_color."""

    def frame_range(self, total_frames: int) -> Iterator[int]:
        """Multiprocessing-safe range iterator. Yields assigned worker chunks and synchronizes self.total_frames."""

    def write_frame(self) -> None:
        """Pipes the current screen buffer to FFmpeg via an asynchronous background daemon thread."""

    def add(self, *mobjects: Node) -> None:
        """Registers World Space MObjects to be rendered by self.render_mobjects()."""

    def render_mobjects(self) -> None:
        """Renders all registered MObjects through self.camera."""

    # ── Flawless Scaling Helpers ──
    def s(self, logical_px: float, min_val: int = 1) -> int:
        """Auto-scales logical 1080p pixel scalar to screen pixels (clamped to min_val)."""

    def sp(self, x: float, y: float) -> Tuple[int, int]:
        """Auto-scales logical 1080p (x, y) point to screen pixels."""

    def srect(self, x: float, y: float, w: float, h: float, min_size: int = 1) -> Rect:
        """Creates screen Rect from logical (x, y, w, h) coordinates."""

    def to_screen_rect(self, rect: Union[Rect, Tuple[float, float, float, float]]) -> Rect:
        """Normalizes rect to screen space (safe against double scaling)."""

    # ── High-Level Auto-Scaling Primitives ──
    def draw_card(self, target=None, rect=(0,0,200,100), bg_color=(14,20,32), border_color=(0,200,255),
                  border_radius=12, border_width=1, alpha=1.0, shadow=False, ...) -> Rect:
        """Draws rounded card panel with auto-scaled dimensions, radius, and border thickness."""

    def draw_pill(self, target=None, text="", font=None, rect=None, pos=None, bg_color=(14,28,48),
                  border_color=(0,220,255), text_color=(0,240,255), border_radius=None,
                  border_width=1, alpha=1.0, pad_x=16, pad_y=8) -> Rect:
        """Draws telemetry pill / status badge with auto-centered text and auto-scaled padding."""

    def draw_text(self, text: str, pos: Tuple[float, float], font="Inter", size=24,
                  color=(255, 255, 255), anchor="topleft", align="left", alpha=1.0,
                  shadow=False, shadow_offset=(2, 2), stroke_width=0, bold=False, italic=False) -> Rect:
        """Studio-grade typography renderer: auto-scales position, font size, drop shadows, and multiline layout."""

    def draw_text_logical(self, target=None, font=None, text="", pos=(0,0), fgcolor=(255,255,255),
                          anchor="topleft", alpha=1.0, shadow=False) -> Rect:
        """Renders text at logical 1080p position with alignment anchor ('topleft', 'center', etc.)."""

    def draw_line_logical(self, target=None, color=(255,255,255), p1=(0,0), p2=(0,0), width=1, alpha=1.0) -> None:
        """Draws line from logical p1 to logical p2 with auto-scaled thickness (min 1px)."""

    def draw_rect_logical(self, target=None, color=(255,255,255), rect=(0,0,100,100), width=0,
                          radius=0, alpha=1.0) -> None:
        """Draws rectangle with logical coordinates, auto-scaled thickness, and corner radius."""

    def draw_circle_logical(self, target=None, color=(255,255,255), center=(0,0), radius=10,
                            width=0, alpha=1.0) -> None:
        """Draws circle with logical center and radius, auto-scaled."""

    def draw_glow_circle(self, center=(0,0), radius=12.0, color=(255,255,255), glow_radius=None,
                         alpha=1.0, glow_alpha=None, core_alpha=1.0, white_core=True,
                         white_core_radius=None, pulse=1.0, target=None) -> None:
        """Draws organic broadcast-grade glowing node/circle using 4-tier luminous vector synthesis (Gaussian blur, zero banding)."""

    def draw_glowing_node(self, center=(0,0), radius=16.0, color=(255,255,255), label=None, sub=None,
                          label_offset=None, glow_radius=None, alpha=1.0, pulse=1.0,
                          white_core=True, target=None, font="Inter", label_size=16, sub_size=13,
                          label_color=None, sub_color=None) -> None:
        """High-level topology/celestial glowing node with optional multi-line HUD text and breathing pulse."""

    def draw_glow_line(self, p1=(0,0), p2=(0,0), color=(255,255,255), width=2.0, glow_width=None,
                       alpha=1.0, white_core=True, target=None) -> None:
        """Draws multi-tier luminous energy chord / laser line with continuous optical Gaussian falloff."""

    def draw_studio_glow(self, center=(0,0), radius=(460.0, 320.0), color=(255,215,0), intensity=1.0,
                          shape="ellipse", rect_size=None, corner_radius=16.0, core_burn=True,
                          spread=1.0, target=None) -> None:
        """Broadcast-grade high-budget physical optical bloom engine (5-octave cascading Gaussian dispersion, photometric specular core burn, zero concentric rings, zero shelves). Replicates Deep Glow / UE5 bloom."""

    def draw_radial_glow(self, center=(0,0), radius=400.0, color=(255,255,255), alpha=0.4,
                         target=None, falloff="gaussian", n_stops=64) -> None:
        """Draws soft atmospheric radial glow / spotlight with zero-banding float32 precision and Gaussian dither."""

    def draw_focal_glow(self, center=(0,0), radius=(420.0, 280.0), color=(255,255,255), alpha=0.35,
                        shape="ellipse", rect_size=None, corner_radius=16.0, core_burn=True, target=None) -> None:
        """Draws studio-grade physical optical glow with 5-octave dispersion kernel. Zero concentric rings, zero 8-bit banding."""

    def draw_ambient_lighting(self, center=None, radius=None, color=(255,255,255), alpha=0.08,
                             falloff="smootherstep", n_stops=96, target=None) -> None:
        """Draws full-canvas unclipped atmospheric ambient wash with C2-continuous Hermite decay. Zero spherical footprint or Mach-band stepping."""

    def get_font(self, font_name: str = "Inter", logical_size: int = 20, bold: bool = False, italic: bool = False) -> SkiaFont:
        """Returns cached SkiaFont auto-scaled to screen resolution. Supports family names ('Inter', 'Fira Code', 'Oswald'), aliases ('code', 'mono', 'title', 'hindi'), and files. PASS LOGICAL SIZE (UNSCALED)."""


    def set_post_processing(self, enabled: bool = True, config: Optional[PostProcessingConfig] = None) -> None:
        """Enables ModernGL cinematic post-processing (Bloom, Tone Mapping, Vignette, Chromatic Aberration)."""

    def add_sound(self, sound_file: str, start_frame: int = 0, gain_db: float = 0.0) -> None:
        """Registers an audio event. (VISUALS-FIRST: Only call if user explicitly requests audio)."""

    # ── Easing Helpers ──
    def tp(self, f: int, start: int, end: int) -> float:
        """Linear normalized progress: clamp01((f - start) / (end - start))."""
    def ease_out3(self, t: float) -> float: return 1.0 - (1.0 - t) ** 3
    def ease_in3(self, t: float) -> float: return t * t * t
    def lerp(self, a: float, b: float, t: float) -> float: return a + (b - a) * t
```

### 2.1.1 Declarative Action-Based Timeline Sequencer (`SceneTimeline`)

Eliminates brittle frame-arithmetic conditionals (`if 30 <= f < 90`) in favor of an intuitive sequencing DSL. Every `GameScene` has an initialized `self.timeline = SceneTimeline(fps=self.fps)`.

```python
class MyExplainerScene(GameScene):
    def setup(self):
        # 1. Sequential Acts (Cursor automatically advances)
        self.timeline.add_action("intro", duration=2.0, ease="easeOut")        # 0.0s -> 2.0s (0-60f)
        self.timeline.add_action("code_type", duration=3.0, ease="easeInOut")  # 2.0s -> 5.0s (60-150f)
        self.timeline.add_action("kpi_pop", duration=2.5, ease="spring")       # 5.0s -> 7.5s (150-225f)
        self.timeline.add_action("outro", duration=1.5, ease="easeInOut")      # 7.5s -> 9.0s (225-270f)

        # 2. Parallel Tracks (Explicit start times)
        self.timeline.schedule("badge_pulse", start=1.5, duration=2.0, ease="easeInOut")

        # 3. Staggered Cascades (e.g. 4 cards staggered by 0.15s)
        self.timeline.stagger("cards", count=4, start=5.0, item_duration=0.8, delay=0.15)

    def draw(self, f: int):
        # Normalized progress [0.0 -> 1.0] with easing applied:
        p_intro = self.timeline.progress("intro", f)
        p_code = self.timeline.progress("code_type", f)

        # Interpolate values directly:
        y_pos = self.timeline.interpolate("intro", start_val=60.0, end_val=140.0, frame=f)
        scale = self.timeline.interpolate("badge_pulse", 0.9, 1.1, f, ease="spring")

        # Query active state or milestone:
        if self.timeline.is_active("kpi_pop", f):
            ...

        # Staggered elements:
        for i in range(4):
            card_p = self.timeline.stagger_progress("cards", i, f)
            # Render card i with card_p
```

### 2.1.2 Automated Audio-to-Kinetic Typography (`KineticTypography`)

Synchronizes word-by-word highlights and dynamic kinetic captions directly to OpenAI Whisper JSON transcripts or standard `.srt` subtitle files.

```python
from engine.scene import KineticTypography

class ExplainerVoiceoverScene(GameScene):
    def setup(self):
        # 1. Initialize kinetic typography renderer
        self.subtitles = KineticTypography(
            fps=self.fps,
            font="Inter",
            font_size=38,
            highlight_color=(0, 229, 255),
            mode="karaoke"  # "karaoke" (full sentence with active word glow) or "pop_word" (TikTok/Shorts style)
        )

        # Ingest directly from Whisper JSON or SRT file:
        self.subtitles.load_srt("voiceover.srt")
        # Or programmatic timestamps:
        self.subtitles.add_sentence("Welcome to the custom Skia animation engine", start_time=1.0, end_time=4.0)

    def draw(self, f: int):
        # Automatically highlights words based on speech timestamps
        self.subtitles.draw(self.screen, f, center=(960, 950), bg_pill=True)
```

### 2.2 Zero-Boilerplate CLI & Scene Runner (`GameScene.run()` / `render_scene`)

All scenes inherit a 1-line execution entry point. You never need to write CLI parsers, resolution lookup tables, or export boilerplate in individual scene files:

```python
from engine import GameScene

class MyScene(GameScene):
    def setup(self): ...
    def draw(self, f): ...

if __name__ == "__main__":
    MyScene.run()  # or render_scene(MyScene)
```

For test files containing automated verification suites:
```python
if __name__ == "__main__":
    PhysicsShowcaseScene.run(test_suite=run_all_physics_test_suite)
```

**Supported Command-Line Flags:**
* `--preview` / `-p` : Interactive scrubber playback window (defaults to HD $1280 \times 720$ for 2.25x faster CPU preview; combine with `--fhd` or `--sd` to override).
* `--render` / `-r` : High-quality production video rendering (defaults to FHD $1920 \times 1080$).
* `--edit` / `-e` : Visual Director (drag-and-drop elements, live sliders, Ctrl+S layout save).
* `--test` / `-t` : Run the scene's automated test suite.
* `-o <file>` / `--output <file>` : Override output video path.
* `--alpha` / `--transparent` : Export transparent overlay video using Apple ProRes 4444 (10-bit Alpha `.mov`) or WebM VP8/VP9 (8-bit Alpha `.webm` when combined with `--webm` or `.webm` extension).
* `--webm` : Export WebM video format.
* `--sd` / `--dev` / `--480p` : Fast draft resolution ($854 \times 480$ landscape or $540 \times 960$ shorts).
* `--hd` / `--720p` : High Definition resolution ($1280 \times 720$ landscape or $720 \times 1280$ shorts). Default for `--preview`.
* `--fhd` / `--1080p` / `--final` : Full production resolution ($1920 \times 1080$ landscape or $1080 \times 1920$ shorts). Default for MP4 video render.
* `--2k` / `--1440p` / `--qhd` : 1440p production resolution ($2560 \times 1440$).
* `--4k` / `--uhd` / `--2160p` : 4K Ultra HD resolution ($3840 \times 2160$ landscape or $2160 \times 3840$ shorts).
* `--still [F]` / `--photo [F]` : Export a crystal-clear single frame still image (PNG) at frame `F` (or frame 0).
* `--pdf [file]` : Export scene keyframe(s) to a multi-page vector PDF document (resolution-independent vector geometry).
* `--lottie [file]` : Export scene animation as compliant Lottie JSON (for Web, iOS, Android, and vector design tools).
* `--svg [file]` : Export scene animation as standalone, cross-browser Animated SVG (SMIL & CSS3).
* `--post` / `--bloom` : Enable ModernGL cinematic post-processing pipeline.
* `-w <N>` / `--workers <N>` : Parallel worker count for multiprocessing (`-w auto` uses all CPU cores).
* `--clean-cache` : Flush and purge compiled LaTeX SVG cache (`engine/typesetting/.svg_cache`).

---

### 2.3 Interactive Layout Anchors & Visual Director (`self.layout`, `--edit`)

Powers the `--edit` Visual Director mode. Provides studio-grade interactive on-canvas manipulation, introspection-based parameter tuning, keyframe animation, and persistence to `[scene]_layout.json`:

```python
# 1. Logical Coordinates (Directly usable with draw_text, draw_card, UI - NO DIVISION NEEDED):
pos = self.layout.logical_pos("title_pos", default=(960, 140))
self.draw_text("HELLO WORLD", pos=pos)

rect = self.layout.logical_rect("main_card", default=(360, 200, 1200, 680))
self.draw_card(rect, bg_color=(18, 24, 40))

# 2. Scaled Screen Coordinates (If blitting raw raster surfaces):
screen_rect = self.layout.rect("card_hero", default=(360, 200, 1200, 680), scaled=True)
screen_pos = self.layout.pos("title_pos", default=(960, 140), scaled=True)

# 3. Numeric Properties:
val = self.layout.val("slider_id", "padding", default=24.0, scaled=False)

# 4. Rigged Characters:
self.layout.character("hero_char", char_instance)
```

#### Visual Director (`--edit`) Hotkeys & Capabilities:
* **Interactive Gizmo**: Click to select. Drag bounding box to move, 8 perimeter handles to resize, top circular handle to **rotate** (hold `Shift` for 15° snapping).
* **Keyframing (`K`, `J`, `L`)**: Press `K` or click `[◆ Keyframe]` to add a keyframe at the playhead; `Shift+K` or `Alt+K` to remove. Jump between keyframes with `J` (previous) and `L` (next). Timeline scrubber renders cyan diamond markers.
* **Non-Destructive Undo / Redo**: `Ctrl + Z` to undo; `Ctrl + Shift + Z` or `Ctrl + Y` to redo.
* **Precision Nudging**: Hold `Alt + Arrow Keys` to nudge selected element by 1 unit (`Shift + Alt + Arrows` for 10 units).
* **Magnetic Playhead Snapping**: Scrubber magnetically snaps within 3 frames of milestone flags and keyframe diamonds (hold `Shift` while scrubbing to bypass).
* **Reset to Default**: Right-click any slider, toggle, or color channel in the property inspector to reset it to its default value.
* **Clean Presentation View (`H`)**: Press `H` to toggle the top-left coordinate/pixel HUD.
* **Escape Hierarchy (`Esc`)**: Press `Escape` once to deselect the active item, a second time to close the Inspector panel, and a third time to exit. `Q` exits directly.
* **Persistence (`Ctrl + S`)**: Saves the active scene layout to `[scene]_layout.json`, automatically loaded and applied across future renders.

---

### 2.4 Multi-Scene Storyboard & Project Orchestrator (`VideoProject`)

Allows authoring, previewing, and batch-exporting entire multi-scene presentations and YouTube documentaries:

```python
from engine import VideoProject
from scenes.scene_1 import IntroScene
from scenes.scene_2 import ExplanationScene
from scenes.scene_3 import OutroScene

project = VideoProject(
    title="How LLMs Work",
    scenes=[IntroScene, ExplanationScene, OutroScene],
    output_file="how_llms_work_master.mp4",
    audio_track="voiceover.mp3"  # Optional audio mux
)

if __name__ == "__main__":
    project.run()
```
* `python project.py --preview` : Continuous real-time scrubber across all scenes in a single playback window.
* `python project.py --render` : Multi-core parallel render across all scenes, automatically stitched into the master video via lossless FFmpeg stream copy.

---

### 2.5 ModernGL Post-Processing (`engine/shaders/`)

Non-destructive offscreen Framebuffer Object (FBO) pipeline with OpenGL 3.3 fragment shaders:

```python
from engine.shaders import PostProcessingConfig

# Presets:
PostProcessingConfig.cinematic()  # Balanced subtle bloom (0.8), soft vignette, ACES film tone mapping
PostProcessingConfig.cyberpunk()  # Intense neon bloom (1.4), chromatic aberration (0.004), vivid saturation
PostProcessingConfig.subtle()     # Minimal clean glow, zero chromatic aberration
PostProcessingConfig.disabled()   # Pure passthrough

# Custom setup:
scene.set_post_processing(True, PostProcessingConfig(
    bloom=True, bloom_intensity=0.8, bloom_threshold=0.5,
    chromatic_aberration=0.002, vignette=True, vignette_intensity=0.3,
    aces_tone_mapping=True, exposure=1.0, contrast=1.05, saturation=1.1
))
```

---

### 2.5 Camera & Transform System (`engine/camera/camera.py`)

```python
class Camera2D:
    def transform(self, wx: float, wy: float) -> Tuple[float, float]:
        """Converts logical World Space (0, 0 = center) to screen pixel coordinates."""
    def inverse_transform(self, sx: float, sy: float) -> Tuple[float, float]:
        """Converts screen pixel coordinates back to logical World Space."""
    def scale(self, logical_size: float) -> float:
        """Scales a logical measurement by camera zoom (logical_size * zoom)."""
```

---

### 2.6 Node Base Architecture (`engine/nodes/`)

```python
class Node:
    x: float = 0.0; y: float = 0.0; scale: float = 1.0; rotation: float = 0.0
    opacity: int = 255; color: Tuple[int, int, int] = (255, 255, 255); visible: bool = True
    def draw(self, surface: Surface, camera: Optional[Camera2D] = None) -> None: pass
    def add_updater(self, fn: Callable[[float], None]) -> None: pass

class NodeGroup(Node):
    """Container that groups multiple MObjects and forwards transforms and opacity."""
    def add(self, *objs: Node) -> "NodeGroup": pass
    def remove(self, *objs: Node) -> "NodeGroup": pass
```

---

## 3. 2D Shapes & Vector Geometry (`engine/geometry/two_d/`)

Comprehensive mathematical vector shapes with stroke animation, fills, gradients, sheen, dashes, and deep mathematical invariants. All live in World Space.

```python
from engine.geometry import (
    # Custom 2D Classes
    Circle2D, Dot2D, Ellipse2D, Arc2D, Sector2D, Ring2D,
    Rect2D, Square2D, RoundRect2D, Triangle2D, RightTriangle2D,
    RegularPolygon2D, Star2D, Polygon2D, SurroundingRect2D,
    # 2D Vector Primitives & Aliases
    Circle, Dot, Ellipse, Arc, Sector, Annulus, Ring,
    Rectangle, Square, RoundedRectangle, Triangle, RightTriangle,
    RegularPolygon, Star, Polygon, SurroundingRectangle
)
```

### 3.1 Standard Mathematical Protocols & Properties (Available on ALL 2D Shapes)
- **Positioning & Bounds**:
  - `get_center() -> Tuple[float, float]`, `get_bounding_box() -> Tuple[float, float, float, float]` (`min_x, min_y, max_x, max_y`)
  - `get_width() -> float`, `get_height() -> float`
  - Cardinal bounds: `get_top()`, `get_bottom()`, `get_left()`, `get_right()`
  - Directional corner: `get_corner(dir: Tuple[float, float])` (e.g., `UP + RIGHT`)
- **Parametric Tracing**:
  - `point_from_proportion(alpha: float) -> Tuple[float, float]`: Traverses perimeter contour from $0.0 \to 1.0$.
- **Dynamic Anchoring**:
  - `surround(mobject, buff=12.0)`: Dynamically sizes and centers around any target mobject.
- **Styling**:
  - `set_color(col)`, `set_stroke(col, width, opacity, background)`, `set_fill(col, opacity)`, `set_sheen(factor, direction)`.

### 3.2 Mathematical Invariants & Subclass Capabilities
- **`Circle` / `Circle2D` & `Dot` / `Dot2D`**:
  - `radius`, `diameter`, `area`, `circumference`, `perimeter`.
  - `point_at_angle(deg)`, `tangent_at_angle(deg)`, `normal_at_angle(deg)`, `arc_length()`.
- **`Ellipse` / `Ellipse2D`**:
  - `a`, `b`, `width`, `height`, `eccentricity`, `focal_distance`, `foci`, `get_foci()`, `get_vertices()`.
- **`Arc` / `Arc2D` & `Sector` / `Sector2D`**:
  - `radius`, `start_angle`, `angle_span`, `arc_length`, `chord_length`, `sector_area`.
  - `get_arc_center()`, `get_start_point()`, `get_end_point()`, `get_midpoint()`.
- **`Annulus` / `Ring` / `Ring2D`**:
  - `R`, `r`, `outer_radius`, `inner_radius`, `width` (thickness), `mean_radius`, `area`.
- **`Rectangle` / `Rect2D` & `Square` / `Square2D`**:
  - `width`, `height`, `side`, `aspect_ratio`, `diagonal`, `area`, `perimeter`.
  - `get_vertices()`, `get_diagonals()`.
- **`RoundedRectangle` / `RoundRect2D`**:
  - `width`, `height`, `corner_radius`, `aspect_ratio`, `area`, `perimeter`.
  - `get_vertices()` (8 boundary tangent transition vertices), `get_corners()` (4 corner curve apexes), `get_corner(direction)`, `point_from_proportion(alpha)`.
  - Pure, clean aesthetic with continuous fillet curvature.
- **`Triangle` / `Triangle2D`**:
  - `a`, `b`, `c`, `side_lengths`, `semiperimeter`, `area`, `inradius`, `circumradius`.
  - `incenter`, `circumcenter`, `orthocenter`, `is_equilateral`, `is_isosceles`, `is_right_angled`.
- **`RightTriangle` / `RightTriangle2D`**:
  - `a` (base), `b` (height), `c` (hypotenuse), `theta`, `theta_deg`, `phi`, `phi_deg`, `inradius`, `circumradius`.
- **`RegularPolygon2D`**:
  - `sides`, `circumradius`, `inradius`, `side_length`, `interior_angle`, `central_angle`, `exterior_angle`.
  - `get_inscribed_circle()`, `get_circumscribed_circle()`.
- **`Star` / `Star2D`**:
  - `points`, `outer_radius`, `inner_radius`, `ratio`, `tip_angle`, `perimeter`, `get_outer_vertices()`, `get_inner_vertices()`.
- **`Polygon` / `Polygon2D`**:
  - Arbitrary vertices polygon with Shoelace `area`, `perimeter`, `side_lengths`, and polygon `centroid`.
- **Polygon & Triangle Side Labels (`side_names`, `rotate_side_labels=True`)**:
  - `Triangle2D`, `RightTriangle2D`, `RegularPolygon2D`, `Polygon2D`, `Rect2D`, `Square2D`, and `RoundRect2D` automatically center each `side_names[i]` label on the midpoint of side `i` and rotate it parallel to that edge (normalized upright into `[-90°, 90°)`), pushed cleanly outward along the edge normal. Pass `rotate_side_labels=False` to force horizontal text.
- **`SurroundingRectangle` / `SurroundingRect2D`**:
  - Framing box that automatically fits around any mobject with customizable `buff` and `corner_radius`.

---

## 4. Typst & Mathematical Typesetting (`engine/typesetting/`)

Hardware-accelerated mathematical equations and rich documents powered by in-memory Typst and Google Skia:
- **Sub-2ms In-Memory Compilation**: Native Rust bindings directly in-process (zero disk I/O, zero subprocesses).
- **Native Bézier Vector Rasterization**: Direct Skia path extraction with zero stepping or pixelation.
- **ModernGL 16x MSAA Hardware Bloom**: Separable Gaussian glow halos and neon luminescence.
- **Stroke-by-Stroke Handwriting Animation**: Frame-driven write animation with luminous spark tracing.
- **Automatic LaTeX-to-Typst Translation**: Transparently converts legacy LaTeX formulas to clean Typst.

```python
from engine.typesetting import Formula, FormulaHighlight, TypstDocument, compile_typst, latex_to_typst, clear_svg_cache

# 1. Typst Formula Node (font_size is logical 1080p points — NEVER pass int(font_size * sc)!):
formula = Formula(
    expression="E = m c^2",
    font_size=64,
    color=(255, 255, 255),
    animation_style="blur",   # "blur", "spark_trace", "cinematic_draw", "pop", "glow_reveal"
    glow=True,
    glow_color=(0, 200, 255),
    glow_radius=8.0,
    centered=True
)
formula.x = 0; formula.y = -40
self.add(formula)

# 2. Frame-tied animated handwriting reveal:
formula.write(self.screen, frame=f, start_frame=60, duration_frames=45, camera=self.camera)

# 3. Dynamic Glow Highlight Box targeting colored symbols:
f_col = Formula(expression=r'#text(fill: rgb("ff2020"))[a^2] + b^2 = c^2')
hl = FormulaHighlight(target=f_col, target_color="#ff2020", color=(255, 200, 50), border_radius=8, glow=True)

# 4. Rich Document Node (headings, syntax-highlighted code blocks, tables, math):
doc = TypstDocument(
    content="""
= Neural Attention Mechanism
Calculated via scaled dot-product:
$ "Attention"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k)) V $

```python
def scaled_dot_product(Q, K, V):
    scores = (Q @ K.T) / np.sqrt(d_k)
    return softmax(scores) @ V
```
""",
    width=650,
    font_size=24,
    centered=True
)
self.add(doc)
```

### Typst Mathematical Syntax Cheat-Sheet:

| Mathematical Concept | Modern Typst Syntax | Legacy LaTeX Equivalent |
| :--- | :--- | :--- |
| **Fractions** | `$ (a + b) / (c + d) $` or `$ frac(a, b) $` | `\frac{a+b}{c+d}` |
| **Powers & Indices** | `$ x_i^2 $` | `x_i^2` |
| **Roots** | `$ sqrt(x) $` / `$ root(3, x) $` | `\sqrt{x}` / `\sqrt[3]{x}` |
| **Greek Letters** | `$ alpha, beta, theta, pi, Delta, sigma $` | `\alpha, \beta, \theta, \pi, \Delta, \sigma` |
| **Integrals** | `$ integral_0^infinity e^(-x^2) dif x $` | `\int_{0}^{\infty} e^{-x^2} dx` |
| **Sums & Limits** | `$ sum_(i=1)^n i $` / `$ lim_(x -> 0) sin(x)/x $` | `\sum_{i=1}^n i` / `\lim_{x \to 0}` |
| **Matrices** | `$ mat(1, 2; 3, 4) $` (square brackets)<br>`$ mat(delim: "(", a, b; c, d) $` | `\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}` |
| **Vectors** | `$ vec(x, y, z) $` / `$ arrow(v) $` | `\begin{pmatrix} x \\ y \\ z \end{pmatrix}` / `\vec{v}` |
| **Cases / Piecewise**| `$ cases(1 "if" x > 0, 0 "otherwise") $` | `\begin{cases} ... \end{cases}` |
| **Multi-line Align** | `$ a &= b + c \ &= d $` | `\begin{align} a &= b + c \\ &= d \end{align}` |
| **Text & Styling** | `$ "Speed" = "dist" / "time" $` / `$ bold(x) $` | `\text{Speed}` / `\mathbf{x}` |
| **Colors** | `#text(fill: rgb("00ffff"))[$x$]` | `\color[HTML]{00FFFF}{x}` |


---

## 5. Mathematical Graphs & Visualization (`engine/graphs/`)

High-performance data visualization powered by ModernGL CPU software rendering (16x MSAA ribbons, mesh fills, and analytic SDF bars/wedges).

All classes re-exported directly on `engine`:

```python
from engine.graphs import (
    Axes, LineGraph, BarChart, Histogram, ScatterPlot,
    PieChart, RiemannArea, Locus, PolarGraph, NetworkTree, Table, Heatmap,
    GradientPalette
)
```

### 5.1 Graph Archetypes Reference

```python
# 1. Coordinate Axes
axes = Axes(x_min=-4, x_max=4, y_min=-2, y_max=2, width=900, height=500, show_grid=True)
px, py = axes.coords_to_px(2.0, 1.5, camera=self.camera)

# 2. Function Plots & Ribbons
line_graph = LineGraph(
    axes,
    series=[{"func": lambda x: math.sin(x) * 1.5, "color": (0, 200, 255)}],
    line_width=3.8, glow=True, fill=True, fill_alpha=0.3
)
line_graph.progress = 0.75  # Sweeps curve from left to right [0.0 .. 1.0]

# 3. Charts
bar_chart = BarChart(values=[12, 24, 18], labels=["A", "B", "C"], bar_color=(0, 210, 255))
pie_chart = PieChart(values=[40, 35, 25], labels=["Python", "C++", "Rust"], donut_ratio=0.45)
scatter   = ScatterPlot(axes, points=[(1, 2), (2, 3.5), (3, 1.2)], glow=True)

# 4. Calculus & Geometry
riemann = RiemannArea(axes, func=lambda x: 0.2 * x**2, n_rects=16, method="midpoint")
locus   = Locus(axes, equation=lambda x, y: x**2 + y**2 - 4)  # Circle of radius 2
polar   = PolarGraph(r_max=3.0, func=lambda theta: 2 * math.cos(3 * theta))

# 5. Networks & Tabular
tree  = NetworkTree(nodes={"A": ["B", "C"], "B": ["D", "E"]})
table = Table(headers=["Algorithm", "Time", "Space"], rows=[["Dijkstra", "O(V²)", "O(V)"]])
```

### 5.2 Synchronized Disappearance Contract
* When calling `.disappear()` or animating `progress` downwards from $1.0 \to 0.0$, all sub-elements (axes, labels, ticks, curves, dots, ribbons) **fade out simultaneously in lockstep**, reaching pure 0-alpha at progress 0.0 with zero lingering ticks.

---

## 6. Rigged 3D + 2.5D Puppet Characters (`engine/characters/`)

Expressive 3D + 2.5D studio avatars with watertight DQS/XPBD torso-arm-leg manifolds, Rhubarb lip-sync (`SpeechSyncTrack`), continuous pose/expression blending, and MediaPipe `MocapClip` retargeting.

```python
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import (
    CharacterConfig, CharacterPresets, Expression, HandPose, PuppetCharacter,
    draw_studio_composited_character, resolve_character_config,
)

# 1. Instantiation (always enable 3D+2.5D manifold on videos/Shorts)
cfg = resolve_character_config("gridnum", "host", wardrobe={"outfit": "suit"})
char = PuppetCharacter(scale_factor=280, config=cfg, use_gl=True)
char.x, char.y = self.CX, self.CY
self.add(char)

# 2. Stateless Spoken Performance (Rhubarb .lipsync.json + Expression Morph + Eye-Lock VOR)
track = SpeechSyncTrack(audio_path=AUDIO_PATH, lipsync_json=LIPSYNC_PATH, transcript_json=TIMELINE, fps=self.fps)
expr = track.sample_expression(t_sec)
char.animate_idle(t_sec, thinking_weight=0.0)
char.set_continuous_expression(weights=expr["weights"], smile_bias=expr["smile_bias"], lock_thinking_arm=True)
char.speak_at(t_sec, track, gestures=True, nod=True, blink=True, lock_lower_body=True)

# 3. C2 Quintic Stateless Transitions (multi-worker deterministic)
char.blend_poses("neutral", "explaining", progress_u)      # 6t^5 - 15t^4 + 10t^3 across joints & 3D hands
char.blend_expressions(Expression.NEUTRAL, Expression.HAPPY, progress_u, smile_bias=0.25)

# 4. Smooth IK/Thinking Weights & Debounced Mocap Replay
char.point_at((target_x, target_y), weight=point_w)        # Continuous Soft-IK + finger transition
clip = extract_mocap_from_video("ref.mp4").smooth()        # 5-7 frame hand debounce + unwrapped angles
char.apply_mocap_at(clip, t_sec, lip_sync_track=track)

# 5. Studio Lighting Render
draw_studio_composited_character(char, self.screen, camera=self.camera)
```

**Available Archetype Presets (`CharacterPresets.<name>()`):**
`default`, `software_eng`, `scientist`, `businessman`, `athlete`, `student`, `child`, `punk`, `gentleman`, `casual`, `aviator`, `woman_leader`, `classic_man`.

---

## 7. Animated Background Systems (`engine/environment/`)

Curated high-budget studio backgrounds engineered with 100% pure Google Skia vector pipelines.
Calibrated with whisper-quiet opacities and center-stage clearance so they sit deep in the Z-depth as true backgrounds without competing with foreground characters, formulas, or diagrams:

```python
from engine.environment import (
    MathGridBackground, GradientBackground, NeuralNetworkBackground, ParticleField, StarField
)

# 1. Flagship Technical Coordinate Plane (Cartesian lines, modern dots, or blueprint crosses)
self.bg = MathGridBackground(
    width=self.W, height=self.H,
    style="lines",              # "lines" (3B1B), "dots" (Linear/Stripe), "crosses" (Blueprint)
    theme="midnight",           # "midnight", "obsidian", "deep_indigo", "emerald_dark", "warm_charcoal"
    minor_opacity=0.10,         # Whisper opacity (10%) keeps foreground math crystal clear
    major_opacity=0.24,         # Subtle structure opacity (24%)
    spotlight=True,             # Radial stage key light pooling behind center stage
    vignette=True,              # Edge shadow falloff focusing viewer on center
    scale=self.scale
)

# 2. Studio Presentation Lighting (Spotlight, horizon wash, or directional linear)
self.bg = GradientBackground(
    width=self.W, height=self.H,
    mode="spotlight",           # "spotlight" (Key light), "horizon" (Floor wash), "linear"
    theme="midnight",           # Theme preset or custom color_a/color_b
    center=(0.5, 0.45),         # Elevated center frames standing characters and whiteboard math
    radius=0.65,                # Stage pool spread
    vignette=True,
    pulse_speed=0.02            # Gentle ±4% ambient breathing
)

# 3. Ambient Synaptic Fabric (AI, algorithms, computational graphs)
self.bg = NeuralNetworkBackground(
    width=self.W, height=self.H,
    theme="midnight",
    center_clearance=0.35,      # Automatically dims near center so formulas/characters never collide
    edge_opacity=0.16,          # Gossamer-thin synapses (16%)
    node_opacity=0.30,          # Micro-nodes (30%)
    pulse_speed=0.005           # Calm, cinematic transmission
)

# 4. Cinematic Ambient Atmosphere (Floating dust motes or camera lens bokeh)
self.bg = ParticleField(
    width=self.W, height=self.H,
    style="dust",               # "dust" (Studio motes), "bokeh" (Out-of-focus orbs), "stars"
    theme="midnight",
    count=70,
    speed=0.15,
    center_clearance=0.25       # Soft radial fade near center stage
)

# Draw per-frame in update_frame(f):
self.bg.draw(self.screen, f)
```

---

## 8. 3D Engine & Camera Systems (`engine/camera/`, `engine/geometry/three_d/`)

Canonical 3D architecture featuring 6-DOF cameras, hardware-accelerated ModernGL rendering (Mesa LLVMpipe with 24-bit Z-buffering, 16x MSAA, and Blinn-Phong/PBR shading), coordinate axes, billboard text, and procedural geometry:

```python
from engine.camera import Camera3D, Camera3D
from engine.geometry.three_d import (
    GL3DScene,
    GL3DMesh,
    GL3DMaterial,
    Axes3D,
    Text3D,
    Cube3D,
    Sphere3D,
    Torus3D,
    Surface3D,
    Wireframe,
)

# 1. Perspective Camera
camera_3d = Camera3D(
    pos=(0, 0, -800),
    look_at=(0, 0, 0),
    fov=60,
    screen_w=self.W,
    screen_h=self.H,
)

# 2. ModernGL 3D Scene Subsystem
gl3d = GL3DScene(width=self.W, height=self.H, camera=camera_3d)
self.add(gl3d)

# 3. Hardware Meshes with PBR/Blinn-Phong Materials:
gold_mat = GL3DMaterial.gold()
cube = GL3DMesh.cube(size=120.0, color=(0, 180, 255)).set_pos(0, 0, 0)
gl3d.add(cube)

# 4. 3D Coordinate Frames & Billboard Text:
axes = Axes3D(length=160, cam=camera_3d)
label = Text3D("Origin", pos3d=(0, 0, 0), cam=camera_3d, font_size=24)
self.add(axes, label)
```

---

## 9. Unified Physics Simulation Subsystem (`engine/physics/`)

Consolidated physics engine providing classical mechanics, particle dynamics, geometric optics, and harmonic waves:

```python
from engine.physics import (
    # Classical Mechanics
    RigidBody, Spring, Pendulum, SpringChain,
    # Particle Dynamics & VFX
    ParticleSystem, Explosion, Trail,
    # Geometric Optics & Ray Tracing
    Ray, RayBundle, Lens, Mirror, OpticsScene,
    # Harmonic & Wave Dynamics
    SineWave, WaveSuperposition, WavePacket, StandingWave,
)

# 1. Classical Mechanics:
spring = Spring(anchor_a=(0, 200), anchor_b=(0, 0), coils=12, rest_length=180)
pendulum = Pendulum(origin=(0, 300), length=220, bob_radius=22, theta0=math.pi / 4)

# 2. Particle Dynamics:
burst = Explosion(x=0, y=0, particle_count=80, colors=[(255, 200, 50), (255, 80, 40)])

# 3. Wave Dynamics:
sine_wave = SineWave(amplitude=60, wavelength=240, speed=2.5, color=(120, 80, 255))

# 4. Geometric Optics:
bench = OpticsScene()
lens  = Lens(x=0, y=0, focal_length=150, diameter=220)
bench.add(lens)
```

---

## 10. Vectors & Directional Fields (`engine/geometry/vectors.py`)

```python
from engine.geometry import Arrow, DoubleArrow, VectorField, AngleArc

# Vectors & Fields:
arrow = Arrow(start_point=(-100, 0), end_point=(150, 80), color=(0, 220, 255), stroke_width=4)
field = VectorField(func=lambda x, y: (-y * 0.1, x * 0.1), bounds=(-400, 400, -300, 300))
```
## 11. UI Components & Dialogue Engine (`engine/ui/`)

The `engine.ui` subsystem provides high-fidelity, GPU-accelerated glassmorphism cards, developer tools, speech bubbles, and narrative dialogue HUDs using Google Skia vector pipelines:

```python
from engine.ui import UIRenderer
# Or directly from the top-level engine:
# from engine import UIRenderer

# In setup():
self.ui = UIRenderer(self)
sc = self.scale

# In draw(f):
# 1. Dialogue HUD (JRPG-style):
self.ui.draw_dialogue_hud(text="Welcome to the neural architecture lesson.", speaker="AI GUIDE", frame=f, scale=sc)

# 2. Definition Callout Card:
self.ui.draw_definition_box(text="Gradient Descent: First-order iterative optimization algorithm.", scale=sc, pos=(400, 300))

# 3. Center Popup / Milestone:
self.ui.draw_center_popup(text="Key Takeaway: Overfitting reduces generalization.", scale=sc)

# 4. Code Window:
self.ui.draw_code_editor(lines=["def loss(y, y_hat):", "    return (y - y_hat) ** 2"], pos=(200, 200), scale=sc)

# 5. Terminal CLI Window:
self.ui.draw_terminal(lines=["> train_model()", "[DONE] Epoch 100/100 complete."], pos=(200, 500), scale=sc)

# 6. Glow Rectangle (Subpixel curved glass card):
self.ui.draw_glow_rect(self.screen, rect=Rect(100, 100, 400, 250), color=(0, 160, 255), radius=16)
```

---

## 12. Procedural Assets & Media Decoders (`engine/assets/`, `media.py`)

Modular vector assets accelerated with ModernGL SDF and 16x MSAA:

```python
from engine.assets import AssetRenderer, Rocket, Car, Blackboard, Monitor, PerspectiveStage
from engine.media import VideoReader, MediaTools

# Attached via self.assets:
self.assets = AssetRenderer(self)

# 1. Rocket (Fuselage, fins, flame):
self.assets.draw_rocket(x=960, y=540, scale=1.5 * sc, frame=f, camera=False)

# 2. Computer Monitor (Returns inner screen Rect for blitting):
screen_rect = self.assets.draw_monitor(x=600, y=400, w=400, h=260, scale=sc, camera=False)

# 3. Blackboard / Lecture Stage:
chalk_rect = self.assets.draw_blackboard(x=200, y=100, w=800, h=500, camera=False)
```

---

## 13. Curated Typography (`engine/fonts/`)

The engine provides 25 commercial-ready, 100% open-source typefaces under the SIL Open Font License (OFL-1.1), bundled directly in `engine/fonts/`.

### Semantic Typography Constants (Available via `from engine import ...`):

```python
from engine import (
    FONT_TITLE,          # "Inter_24pt-Bold.ttf"
    FONT_BODY,           # "Inter_24pt-Medium.ttf"
    FONT_ITALIC,         # "Inter_24pt-Italic.ttf"
    FONT_HINDI_TITLE,    # "NotoSansDevanagari-Bold.ttf"
    FONT_HINDI_BODY,     # "NotoSansDevanagari-Medium.ttf"
    FONT_DISPLAY,        # "Oswald-Bold.ttf"
    FONT_COMPACT,        # "Teko-Bold.ttf"
    FONT_DYNAMIC,        # "Khand-Bold.ttf"
    FONT_CODE,           # "FiraCode-Medium.ttf"
    FONT_MONO,           # "JetBrainsMono-Regular.ttf"
    FONT_HUD,            # "ShareTechMono-Regular.ttf"
    FONT_HANDWRITING,    # "Caveat-Medium.ttf"
    FONT_BRUSH,          # "KolkerBrush-Regular.ttf"
)

# Usage in any scene:
self.title_font = self.get_font(FONT_TITLE, 48)
self.code_font  = self.get_font(FONT_CODE, 28)
self.hindi_font = self.get_font(FONT_HINDI_TITLE, 36)
```

### Standard 1080p Hierarchy (Pass UNSCALED to `self.get_font`):

| Role / Hierarchy | Standard 1080p Size | Recommended Font | Typical Use Case |
| :--- | :---: | :--- | :--- |
| **Hero Title / Banner** | **44 – 52 pt** | `FONT_TITLE`, `FONT_DISPLAY` | Scene main headers, titles |
| **Section Header (H2)** | **30 – 34 pt** | `FONT_TITLE`, `FONT_DISPLAY_MD` | Card titles, blackboard headers |
| **Subtitles & Badges** | **20 – 22 pt** | `FONT_BODY`, `FONT_DYNAMIC` | Header subtitles, telemetry pills |
| **Body & Explanations** | **22 – 26 pt** | `FONT_BODY`, `FONT_ITALIC` | Bullet points, descriptions |
| **Monospace / Code / HUD**| **18 – 22 pt** | `FONT_CODE`, `FONT_HUD` | Code windows, mathematical indices |
| **Hindi / Devanagari** | **28 – 36 pt** | `FONT_HINDI_TITLE`, `FONT_HINDI_BODY` | Multilingual titles, dialogue |

### Mathematical Typesetting Hierarchy (`Formula` & `get_latex`)

| Mathematical Role | Standard 1080p Size | Recommended Constant | Visual Context & Purpose |
| :--- | :---: | :---: | :--- |
| **Hero Focal Centerpiece** | **110 – 120 pt** | `FONT_SIZE_HERO` (115) | Spotlight equation at screen center commanding 35–45% viewport width (e.g. $3+4 \times 2$, $E=mc^2$). |
| **Display / Section Heading** | **90 – 100 pt** | `FONT_SIZE_TITLE` (96) | Bold, cinematic top banner occupying 35–55% viewport width (e.g. $\mathrm{Arithmetic}$, $\mathrm{Number\ Theory}$). |
| **Column Hero Equation** | **72 – 80 pt** | `FONT_SIZE_EQUATION_LG` (76) | Prominent equations inside multi-column grids (e.g. $p \times q \to N$, $N \to p \times q$). |
| **Concept Header / Digits** | **50 – 58 pt** | `FONT_SIZE_HEADING` (54) | Subsection headers (e.g. $\mathrm{Prime\ Numbers:}$), chalkboard digits, grid numbers. |
| **Stacked Operations** | **52 – 60 pt** | `FONT_SIZE_EQUATION` (56) | Multi-line calculation steps (e.g. $\mathrm{Addition:}\ 3+4=7$). |
| **Column Sub-header** | **42 – 48 pt** | `FONT_SIZE_SUBHEADING` (44) | Column status subtitles (e.g. $\mathrm{Easy\ to\ compute}$, $\mathrm{Hard\ to\ reverse}$). |
| **Definition Body Text** | **40 – 48 pt** | `FONT_SIZE_BODY` (44) | Natural language explanatory text, definitions, sentences (60–75% viewport container). |
| **Accents / Examples** | **38 – 42 pt** | `FONT_SIZE_EXAMPLES` (40) | Highlighted examples, lists (e.g. $\mathrm{Examples:}\ 2, 3, 5, 7, 11\dots$). |
| **Secondary Labels** | **34 – 40 pt** | `FONT_SIZE_LABEL` (38) | Concrete worked examples, secondary annotations (e.g. $13 \times 17 \to 221$). |
| **Scale / Ruler / Ticks** | **26 – 32 pt** | `FONT_SIZE_TICK` (28) | Axis markers, number lines, ruler tick numbers. |
| **Footnotes / Badges** | **20 – 24 pt** | `FONT_SIZE_CAPTION` (22) | Footnotes, subtle badges, metadata tags. |

### Line Spacing & Padding Formula
```python
curr_py = card_rect.y + int(60 * sc)
for line in lines:
    ts, tr = self.font_body.render(line, fgcolor=(220, 235, 255))
    self.screen.blit(ts, (card_rect.x + int(32 * sc), curr_py))
    curr_py += int(44 * sc)  # Spacing must scale with sc!
```

### Font File Inventory
* **Sans-Serif**: `Inter_24pt-Bold.ttf`, `Inter_24pt-Medium.ttf`, `Inter_24pt-Italic.ttf`
* **Multilingual (Devanagari / Hindi)**: `NotoSansDevanagari-Bold.ttf`, `NotoSansDevanagari-Medium.ttf`, `NotoSansDevanagari-Regular.ttf`, `NotoSansDevanagari-SemiBold.ttf`
* **Monospace**: `ShareTechMono-Regular.ttf`, `FiraCode-Medium.ttf`, `FiraCode-Bold.ttf`, `JetBrainsMono-Bold.ttf`, `JetBrainsMono-Regular.ttf`
* **Display / Condensed**: `Oswald-Bold.ttf`, `Oswald-Medium.ttf`, `Teko-Bold.ttf`, `Teko-Medium.ttf`, `Teko-Regular.ttf`, `Khand-Bold.ttf`, `Khand-Medium.ttf`, `Khand-Regular.ttf`, `Khand-SemiBold.ttf`
* **Handwriting / Chalk**: `Caveat-Medium.ttf`, `KolkerBrush-Regular.ttf`

---

## 14. Mathematical Graphs & Dynamic Calculus Suite (`engine/graphs/`)

Full engine support for continuous function plotting, differential geometry, integral calculus, statistical charting, and algebraic topology. All graphs are mathematically exact, resolution-invariant, and dynamically animatable per-frame.

```python
from engine.graphs import (
    Axes, LineGraph, Tangent, Secant, ProjectionLines,
    IntersectionMarker, RiemannArea, Locus, PolarGraph,
    BarChart, Histogram, ScatterPlot, PieChart, NetworkTree,
    Table, Heatmap
)
```

### 14.1 Coordinate Axes (`Axes`)
High-precision coordinate frames supporting linear or logarithmic decades, custom tick intervals, gridlines, dual axes (`twin_x`, `twin_y`), boxed frame mode (`box_mode=True`), and factory helper methods:

```python
axes = Axes(
    x_range=(-5, 5), y_range=(-3, 3),
    origin_px=(480, 270), width_px=800, height_px=450,
    show_grid=True, show_labels=True,
    x_log=False, y_log=False
)
# Forward & Inverse Coordinate Invariants:
px, py = axes.coords_to_px(x=2.0, y=1.0)
x, y = axes.px_to_coords(px, py)

# Vector Math Factory Suite:
curve = axes.plot(lambda x: np.sin(x), x_range=(-4, 4), color=(0, 220, 255))
tangent = axes.get_tangent(curve, x_val=1.2, length=200, show_slope=True)
secant = axes.get_secant(curve, x1=0.5, x2=2.0, show_triangle=True, show_slope=True)
riemann = axes.get_riemann_area(lambda x: 0.2*x**2, x_range=(0, 4), n_rects=16, rule="trapezoid")
proj = axes.get_projection_lines(axes.coords_to_px(2.0, 1.0))
```

### 14.2 Function Plotting & Differential Geometry (`LineGraph`, `Tangent`, `Secant`)
- **`LineGraph`**: Multi-series continuous graphs, gradient under-curve fills, multi-tier luminous laser bloom, glowing tracer heads, and continuous parametric curves (`"parametric": True`, `x_func`, `y_func`, `t_min`, `t_max`).
- **`fill_between`**: High-precision Skia area shading between two continuous curves with customizable color and alpha.
- **`Tangent`**: Differential tangent line with exact central difference slope $f'(x_0)$, dual-glow contact dot, slope HUD readout badge, and optional dashed projection lines.
- **`Secant`**: Secant line through $(x_1, f(x_1))$ and $(x_2, f(x_2))$, dual contact dots, $\Delta x, \Delta y$ right triangle with translucent fill and dashed legs, high-contrast dark pills for $\Delta x$ and $\Delta y$, and secant slope HUD badge.
- **`ProjectionLines`**: Dashed drop lines to X and Y axes with real-time coordinate badge.
- **`IntersectionMarker`**: Curve-to-curve root intersection indicators with glowing halos and coordinate tags.

### 14.3 Integral Calculus & Quadrature (`RiemannArea`)
Exact numerical Riemann integration with analytical composite Simpson quadrature:
- **Evaluation Rules**: `"midpoint"`, `"left"`, `"right"`, `"trapezoid"` (quadrilaterals with slanted tops following curve gradient), `"simpson"`, `"upper"`, `"lower"`.
- **Mathematical Invariants**: Calculates analytical `exact_integral`, slab approximation `approx_integral`, and signed `error`.
- **Live Stats HUD**: Set `show_stats=True` with flexible placement (`stats_position="top-center"`, `"top-left"`, `"top-right"`) to render a glass HUD badge displaying $\int f(x)dx$, $\sum f(x_i)\Delta x$, and numerical Error.

### 14.4 Implicit Algebraic Curves & Contours (`Locus`)
Renders zero-crossing contours $f(x, y) = 0$ via a sub-grid linear edge interpolation **Marching Squares** algorithm.
- Resolves all disconnected branches, holes, and bifurcations (e.g. Cassini ovals, lemniscates, elliptic curves) with $C^1$ quadratic spline smoothing and multi-tier glowing bloom.
- **Dynamic Morphing**: Invoke `locus.update_constraint(new_func)` to smoothly animate algebraic curves across topological bifurcations.

### 14.5 Polar Coordinates (`PolarGraph`)
Concentric polar grids with rays and radial coordinate mappings:
- **Dynamic Rose Curves**: Animate $r(\theta, t)$ in real-time via `polar.update_func()`.
- **Radius Tracer**: Set `show_tracer=True` with `tracer_theta` to draw a rotating radius arm, glowing tracer head, and bounded $(r, \theta)$ HUD readout.
- **Polar Tangent**: Set `show_tangent=True` to render the differential velocity vector in polar space.
- **Translucent Fill**: Set `fill=True` to shade the polar petal area.

### 14.6 Discrete & Statistical Charts (`BarChart`, `Histogram`, `ScatterPlot`, `PieChart`)
- **`BarChart`**: Vertical/horizontal categorical bars, multi-color palette gradients, top/inside value labels, and sorted orderings.
- **`Histogram`**: Statistical distribution binning, automated frequency counts, and distribution curves.
- **`ScatterPlot`**: Cartesian point clouds, variable point radii, individual point coloring, and coordinate markers.
- **`PieChart`**: Radial sector slices, donut mode with inner radius hole, percentage labels, and radial explosion offsets.

### 14.7 Networks, Tables & Heatmaps (`NetworkTree`, `Table`, `Heatmap`)
- **`NetworkTree`**: Topological directed/undirected graphs, hierarchical trees, progression trees, glowing nodes, and directed arrow edges.
- **`Table`**: Formatted mathematical and logic tables with LaTeX math, alternating row colors, header gradient palettes, cell borders, custom font sizes (`header_font_size`, `cell_font_size`), bold cell typography (`bold_cells=True`, `header_font_name`, `cell_font_name`), and optional glassmorphic status pill badges (`bool_pill=False`, `pill_width`, `pill_height`, `pill_radius`).
- **`Heatmap`**: 2D intensity & correlation matrix grids with continuous color ramps (`VIRIDIS`, `COOLWARM`, `INFERNO`, `PLASMA`), cell value annotations, and row/column headers.

---

## 15. Mandatory Cleanup & Asset Hygiene

To ensure the workspace remains pristine and free from leftover build artifacts:
- **Scratch Files**: Any temporary evaluation files, scratch scripts (in `scratch/`), frame dumps (in `scratch_frames/`), or test video renders created during design and verification must be deleted once implementation is verified.
- **Visuals-First Rule**: Unless explicitly requested by the user, do NOT attach audio files or invoke `self.add_sound()`. Focus solely on visual elegance, fluid motion, and mathematical precision.

---

## 16. Procedural 3D Geometry & Physically-Based Shading (`engine/geometry/three_d/`)

Comprehensive 3D procedural shapes with dual rendering pipelines: hardware ModernGL GPU shaders (microfacet GGX PBR specular, Cook-Torrance lighting, studio HDRI reflections, Fresnel rim, ACES filmic tone mapping) and Skia CPU software rasterization.

```python
from engine.geometry.three_d import (
    # Polyhedra & Platonic Solids
    Cube, Cuboid, Prism, Pyramid, Tetrahedron, Octahedron, Icosahedron, Dodecahedron,
    # Curved Solids & Manifolds
    Sphere, Cylinder, Cone, Capsule, Hemisphere, Frustum, Torus, Surface, ParametricSurface
)
```

### 16.1 Polyhedra Edge Visualization & Multi-Color Edge System
Polyhedra support precise edge toggling and rich edge color visualization:
- **Edge Toggles**: `show_edges: bool = True`.
- **Edge Color (`edge_color`)**: Single RGB tuple `(r, g, b)` applied to all edges.
- **Multi-Color Edges (`edge_colors`)**: Supports distinct colors per edge for visualization:
  - **Sequence / List**: `edge_colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)]`
  - **Preset `"rainbow"` / `"hsv"`**: Automatically computes a smooth HSV spectrum across all edges.
  - **Preset `"axes"` / `"axis"` / `"xyz"`**: Coordinates-aligned colors (X=Red, Y=Green, Z=Blue).
  - **Dictionary Mapping**: `{edge_idx: (r, g, b)}` or `{(v1, v2): (r, g, b)}`.
  - **Callable**: `fn(edge_idx, p1, p2) -> (r, g, b)`.
- **Mutators & Properties**: `.set_edges(show=True, colors="axes", width=2.5)`, `.set_edge_colors(...)`, `.set_edge_color(...)`, `.show_edges`.
- **Geometric 3D Tube Meshes (`to_tube_mesh()`)**: Converts wireframe edges and vertices to true 3D cylindrical tubes and spherical ball joints with per-edge vertex attributes.

### 16.2 Curved Solids & Manifolds Mathematical Grid System
For curved solids (`Sphere`, `Cylinder`, `Cone`, `Capsule`, `Hemisphere`, `Frustum`, `Torus`, `ParametricSurface`), wireframes are authored as mathematical UV coordinate grids rather than generic polyhedral facets:
- **Grid Toggles**: `show_grid: bool = True`.
  - When `show_grid=False`, edge list is empty and the solid renders with pure smooth PBR curvature and specular highlights.
  - When `show_grid=True`, true mathematical parallels and meridians are generated.
- **Grid Styling**:
  - `grid_color: Tuple[int, int, int]` (e.g. `grid_color=(0, 240, 255)`).
  - `grid_alpha: int` (0–255).
  - `grid_width: float` (stroke thickness in px).
  - `grid_step: int`, `lat_step: int`, `lon_step: int` (subdivision density control).
- **Mutators & Properties**: `.set_grid(show=True, color=(255, 200, 50), step=2)`, `.set_grid_color(...)`, `.show_grid`.
- **Bidirectional Aliases**: `show_edges` on curved shapes transparently maps to `show_grid`, and `show_grid` on polyhedra transparently maps to `show_edges`.

---

## 17. Studio UI & Glassmorphism Subsystem (`engine/ui/`)

High-performance, resolution-invariant UI framework built directly on Google Skia. All components support real-time per-frame animation, multi-layer luminous glows, analytical signed distance fields (SDF), glassmorphism, and proportional resolution scaling.

Access UI rendering either via standalone functions or the unified facade `self.ui` (`UIRenderer`):

```python
from engine.ui import (
    render_sdf_card, draw_glass_card, draw_stat_pill, draw_indicator_badge,
    PhraseChipRow, ChipToken, draw_phrase_relation, draw_studio_card_group, draw_curve_callout_pill, draw_studio_pill,
    draw_center_popup, draw_titled_popup, draw_definition_box, draw_comparison_card, draw_annotation_tag,
    draw_code_editor, draw_terminal_window,
    draw_dynamic_box, draw_dynamic_checklist, draw_dialogue_hud,
    draw_comic_speech_bubble, draw_dynamic_speech_bubble,
    UIRenderer
)
```

### The 6 Architectural Buckets:
1. **Studio Typography & Editorial Relations (`engine/ui/phrase_chips.py`)**: *(Optional borderless `Inter`/`Oswald` relation UI alongside baseline-locked `Formula.write()`; zero box-in-box nesting)*
   - `PhraseChipRow` / `draw_phrase_relation`: Animated borderless `Inter`/`Oswald` relation typography (`boxed=False, dock=False` by default) with crisp vector operators (`->`, `==>`, `!=`, `>`, `+`, `=`), masked baseline slide-up reveals, and sleek animated accent underlines synced to vocal `emphasis` (with optional single-layer `boxed=True` or `dock=True`—never nested box-in-box).
   - `draw_studio_card_group`: Renders ONE single outer SDF card shell, uppercase `Oswald` title, hairline gradient rule, and borderless editorial `PhraseChipRow` inside ONE unified Skia transform so child elements never float, scale out of sync, or nest double boxes.
   - `draw_curve_callout_pill`: Anchors a glowing data dot, hairline telemetry stem, and masked pill badge strictly at `graph.coords_to_world(x, y)`.
   - `draw_studio_pill`: Single tactile SDF pill + dot + sans text under one unified transform.
2. **Cards & Badges (`engine/ui/cards.py`)**:
   - `render_sdf_card`: Analytical SDF rounded rectangles with specular lighting, multi-stop gradient fills, and luminous glows.
   - `draw_glass_card`: Frosted glassmorphism surface with customizable corner radii, border gradients, and specular highlights.
   - `draw_indicator_badge`: Multi-layer glowing status indicator with pulsating outer halo, accent ring, and core dot.
3. **Popups, Callouts & Annotations (`engine/ui/popups.py`)**:
   - `draw_center_popup` (alias: `draw_takeaway_popup`): Spring-scaled modal window with dimmed background, title, and bullet points.
   - `draw_titled_popup` (alias: `draw_theorem_callout`): Mathematical theorem or key callout box with accent top bar and subtitle.
   - `draw_definition_box` (alias: `draw_definition_card`): High-contrast term definition card with topic header badge and typewriter animation.
   - `draw_comparison_card`: Side-by-side comparative analysis card with dual columns, accent pills, bullets, and vertical etched "VS" divider.
   - `draw_annotation_tag`: Floating callout tag with multi-layer glowing target dot, anti-aliased leader line, and glass text card.
4. **Developer Tools (`engine/ui/developer.py`)**:
   - `draw_code_editor`: Glassmorphic IDE with macOS window controls, line numbers, and token-based syntax highlighting.
   - `draw_terminal_window`: Dark CLI terminal window with window controls, colored prompt glyphs, and command execution text.
5. **Motion & HUD Elements (`engine/ui/motion.py`)**:
   - `draw_stat_pill`: Compact HUD KPI badge with glowing indicator dot, muted label, bold metric, and SDF rounded pill background.
   - `draw_dynamic_box` (alias: `draw_sliding_card`): Directional sliding card supporting spring entrance from top, bottom, left, or right.
   - `draw_dynamic_checklist` (alias: `draw_checklist`): Staggered animated checklist with smooth cascading row entries and glowing checkmarks.
   - `draw_dialogue_hud`: Narrative JRPG dialogue HUD with speaker nameplate badge, typewriter text, and animated indicator arrow.
6. **Speech Bubbles (`engine/ui/speech_bubble.py`)**:
   - `draw_comic_speech_bubble` / `draw_dynamic_speech_bubble` (alias: `draw_speech_bubble`): Dynamic speech bubble with adaptive pointer tail, glass backing, and smooth spring entrance.

---

## 18. Presentations & Documents Subsystem (`engine.presentation` & `engine.documents`)

The engine provides dedicated, specialized subsystems for client decks and structured documentation. Every deliverable has its own dedicated lifecycle and base class, while sharing unified brand tokens.

### 18.1 Dual-Engine 16:9 Presentation Decks (`SlideDeck` - `engine.presentation`)
Generates executive-tier 16:9 presentation slides with dual-engine export:
1. **Typst 16:9 PDF Slides**: Vector typography and subpixel mathematical formulas for conference keynotes and board reviews.
2. **Native Microsoft PowerPoint (`.pptx`)**: 100% editable OpenXML presentations with corporate template ingestion and 3x supersampled high-DPI retina math equations (300+ DPI on 4K/8K displays).

```python
from engine.presentation import SlideDeck, SLIDE_THEMES

# Available themes: "dark", "midnight", "light", "minimal", "cyberpunk", "executive", "emerald"
deck = SlideDeck(
    title="Next-Gen Architecture",
    subtitle="Executive Deck",
    presenter="Engineering Lead",
    theme="midnight",          # Curated palette or custom hex/RGB
    template="brand.pptx",     # Optional corporate template ingestion
)

# 1. Title Slide
deck.add_title_slide(subtitle="High-Performance Animation & Visual Synthesis")

# 2. Standard Bullet + High-DPI Math Slide
deck.add_slide(
    title="Mathematical Foundations",
    bullets=["Subpixel antialiasing with Google Skia", "Deterministic physics and spline motion"],
    math=r"E^2 = (p c)^2 + (m_0 c^2)^2",
)

# 3. KPI Metrics Slide
deck.add_metrics_slide("Operational Metrics", [
    {"value": "0.4ms", "label": "Draw Latency", "delta": "10x Faster"},
    {"value": "100%", "label": "Permissive License", "delta": "Zero GPL"},
    {"value": "4K 60", "label": "Native Output", "delta": "Retina Ready"},
])

# 4. Comparison Columns Slide
deck.add_comparison_slide("Architecture Comparison", [
    {"header": "Antigravity", "badge": "Custom Engine", "points": ["Native Skia GPU", "Dual PDF & PPTX", "Vector Lottie"]},
    {"header": "Legacy Tools", "badge": "Fragmented", "points": ["Slow Cairo/PIL", "Raster video only", "Heavy JSON"]},
])

# 5. Timeline / Roadmap Slide
deck.add_timeline_slide("Execution Roadmap", [
    {"step": "Q1", "title": "Engine Core", "desc": "Skia 2D & ModernGL 3D"},
    {"step": "Q2", "title": "Publishing", "desc": "Dual Typst & PowerPoint"},
    {"step": "Q3", "title": "Web & Mobile", "desc": "Vector Lottie & Wasm"},
])

# 6. Structured Data Table Slide
deck.add_table_slide(
    "Benchmark Matrix",
    ["Pipeline", "Antigravity", "Industry Standard"],
    [["Vector Math", "0.2ms (Typst)", "2.4s (LaTeX)"], ["Raster Latency", "0.4ms", "14.2ms"]],
)

# 7. Quotation Slide
deck.add_quote_slide(
    quote="Simplicity is prerequisite for reliability.",
    author="Edsger W. Dijkstra",
    role="Turing Award Laureate",
)

# 8. Section Header Slide
deck.add_section_header_slide("02", "Deep Architecture", "Subsystem breakdown and execution flow")

# 9. Process Flow Diagram Slide
deck.add_process_flow_slide("Delivery Pipeline", [
    {"title": "1. Ingest", "desc": "Client brief / script"},
    {"title": "2. Synthesize", "desc": "Dynamic visual layout"},
    {"title": "3. Polish", "desc": "Brand palette & tokens"},
    {"title": "4. Export", "desc": "PPTX & vector PDF"},
])

# 10. Team Grid Slide
deck.add_team_slide("Core Leadership", [
    {"name": "Dr. Sarah Chen", "role": "Head of Engine"},
    {"name": "Alex Rivera", "role": "Design Lead"},
    {"name": "Marcus Vance", "role": "Infrastructure"},
])

# 11. FAQ / Q&A Slide
deck.add_faq_slide("Frequently Asked Questions", [
    {"question": "Are PPTX slides editable?", "answer": "Yes, native OpenXML shapes and text."},
    {"question": "How sharp are math formulas?", "answer": "3x supersampled Skia rendering at 300+ DPI."},
])

# Dual-format compilation:
deck.export_pptx("presentation.pptx")
deck.export_pdf("presentation.pdf")
```

### 18.2 Multi-Page PDF Documents (`PDFDocument` - `engine.documents`)
Powered by Typst and Google Skia, `PDFDocument` compiles structured technical reports, whitepapers, and briefs in milliseconds with embedded typography and vector equations.

```python
from engine.documents import PDFDocument, DOC_THEMES

# Available themes: "corporate", "editorial", "dark_terminal", "cyberpunk", "minimal", "emerald"
doc = PDFDocument(
    title="Latent Space Dynamics",
    subtitle="High-Dimensional Embedding Analysis",
    author="Gridnum Research Lab",
    date="November 2026",
    paper="a4",                 # "a4", "letter", etc.
    theme="corporate",          # Built-in curated theme or custom palette
    show_page_numbers=True,
    footer_text="Confidential — Prepared for Client Deliverable",
)

# 1. Executive Abstract & High-Impact KPIs
doc.add_abstract("Embeddings represent semantic geometry across layers.")
doc.add_kpi_cards([
    {"value": "99.4%", "label": "Precision", "delta": "+2.1%"},
    {"value": "0.4ms", "label": "Draw Latency", "delta": "10x Faster"},
])

# 2. Editorial Pull Quote & Section Headings
doc.add_heading("1. Mathematical Formulation", level=1)
doc.add_quote("Simplicity is prerequisite for reliability.", author="Edsger W. Dijkstra")
doc.add_paragraph("Embeddings represent semantic geometry across layers.")
doc.add_math(r"\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V")

# 3. Technical Parameters & Specifications (Key-Value Block)
doc.add_key_value_list({
    "Rasterization Core": "Google Skia with Direct3D/Metal backend",
    "3D ModernGL": "OpenGL 3.3+ Core Profile",
    "Typst Compiler": "In-memory vector typst v0.12",
})

# 4. Multi-Column Layout
doc.add_columns(
    columns=[
        "=== Architecture A\nSubpixel antialiased rendering with hardware acceleration.",
        "=== Architecture B\nNative vector Typst compilation for publication publishing."
    ],
    ratios=["1fr", "1fr"],
)

# 5. Roadmap Timeline & Checklist
doc.add_timeline([
    {"step": "01", "title": "Token Sync", "desc": "Palette & fonts", "date": "Week 1"},
    {"step": "02", "title": "Synthesis", "desc": "Layout compilation", "date": "Week 2"},
])
doc.add_checklist([
    ("Google Skia subpixel antialiasing validated", True),
    ("Deterministic frame reproduction verified", True),
])

# 6. Data Tables (CSV string or list of dicts)
doc.add_data_table("Metric,Value,Status\nPrecision,99.4%,Optimal\nLatency,0.4ms,Ultra-Fast")

# Multi-format exports:
doc.save("whitepaper.pdf")
doc.export_images("output_pages/", ppi=144)   # High-DPI PNGs
doc.export_svgs("output_svgs/")               # Vector SVGs
```

### 18.3 Social PDF & Image Carousels (`PDFCarousel` - `engine.documents`)
A specialized builder designed specifically for high-converting social carousels (LinkedIn Document Carousels, Instagram Swipes, Twitter/X Cards):
- Aspect ratio presets: `linkedin_portrait` (1080x1350, 4:5), `square` (1080x1080, 1:1), `landscape` (1920x1080, 16:9), `story` (1080x1920, 9:16).
- Built-in header branding: author name, handle (`@username`), brand tag pill, and dynamic progress bar (`[ ===------- ]`).
- Curated slide archetypes: Cover/Hook, Educational Content, Split Diagram, Quote, Checklist, CTA.

```python
from engine.documents import PDFCarousel

carousel = PDFCarousel(
    preset="linkedin_portrait",      # 4:5 Aspect Ratio (1080 x 1350 pt)
    theme="dark",                    # "dark", "midnight", "light", "corporate", "cyberpunk", "emerald"
    author_name="Studio Lead",
    handle="@antigravity",
    brand_tag="SYSTEM DESIGN",
)

# 1. Cover / Hook Slide
carousel.add_cover_slide(
    headline="The 5 Golden Rules of Video Architecture",
    subtitle="How to build high-performance visual pipelines.",
    tag="PLAYBOOK",
    swipe_hint="Swipe to learn →",
)

# 2. Numbered Content Slide with Math & Takeaway
carousel.add_content_slide(
    step="RULE 01",
    title="Vector Math Over Pixels",
    points=[
        "Render formulas with native Typst or supersampled Skia.",
        "Guarantee 300+ DPI crispness on 4K and 8K displays.",
    ],
    math=r"E^2 = (p c)^2 + (m_0 c^2)^2",
    takeaway="Mathematical precision establishes immediate credibility.",
)

# 3. Authority Quote Slide
carousel.add_quote_slide(
    quote="Simplicity is prerequisite for reliability.",
    author="Edsger W. Dijkstra",
    role="Turing Award Laureate",
)

# 4. Actionable Checklist Slide
carousel.add_checklist_slide(
    title="Production Health Checklist",
    items=[
        ("Separate workflows for Video, Slides, PDFs & Lottie", True),
        ("Sub-50KB pure vector Lottie animations", True),
    ],
    summary="Audit these pillars before shipping.",
)

# 5. Conversion Call-To-Action (CTA) Slide
carousel.add_cta_slide(
    headline="Level Up Your Engine",
    subtext="Follow for weekly deep-dives into graphics engineering.",
    handle="@antigravity",
    button_label="Follow for More",
    website="https://antigravity.studio",
)

# Dual-format exports:
carousel.save("carousel.pdf")                   # Ready to drag & drop into LinkedIn
carousel.export_images("carousel_slides/", ppi=72)  # 1080x1350 PNGs for Instagram/Twitter
```

### 18.4 Marketing Graphics & Visual Asset Studio (`GraphicCanvas` - `engine.graphics`)
A dedicated high-resolution static canvas builder for video thumbnails, social channel banners, procedural device mockups, and marketing assets:
- **Presets (`GRAPHIC_PRESETS`)**: `youtube_thumbnail` (1280x720), `youtube_banner` (2560x1440), `shorts_thumbnail` (1080x1920), `instagram_square` (1080x1080), `instagram_portrait` (1080x1350), `twitter_header` (1500x500), `twitter_post` (1200x675), `linkedin_banner` (1584x396), `opengraph` (1200x630), `wallpaper_4k` (3840x2160).
- **Procedural Hardware & OS Mockup Frames**: macOS Terminal/Window, Browser Chrome with URL pill, iPhone 16 Pro with Dynamic Island, and MacBook Pro laptop.
- **High-CTR Visual Elements**: Curved Bézier arrows with glowing heads, curiosity emphasis rings, "VS" comparison medallions, and glowing KPI stat cards.

```python
from engine.graphics import (
    GraphicCanvas,
    GRAPHIC_PRESETS,
    generate_thumbnail_variants,
    generate_multiplatform_suite,
)
from engine.ui import CodeBlock

# 1. Initialize canvas with preset resolution
canvas = GraphicCanvas(preset="youtube_thumbnail", font="Inter")

# 2. Atmospheric Background & Blueprint Grid
canvas.set_gradient_background((10, 16, 28), (4, 7, 14), direction="diagonal")
canvas.draw_blueprint_grid(micro_step=40, major_step=160, alpha=0.3)
canvas.draw_radial_glow((1000, 360), radius=550, color=(0, 229, 255), alpha=0.3)

# 3. High-CTR Headline with Drop Shadow
canvas.add_badge("STUDIO MASTERCLASS", pos=(80, 70), font_size=20)
canvas.add_headline(
    title="STOP BUILDING SLOW ENGINES",
    subtitle="10x Faster Video, PPTX & Lottie Synthesis with Skia",
    pos=(80, 140),
    size=56,
    subtitle_size=24,
)

# 4. Procedural macOS Window Frame with Code Viewport
code_surface = CodeBlock(
    code="def render():\n    return gpu.rasterize(60)",
    lang="python",
    window_chrome=False,
    width=500.0,
).render_surface()

canvas.add_macos_window(
    rect=(80, 380, 540, 260),
    title="pipeline.py — zsh (60 FPS)",
    content_surface=code_surface,
)

# 5. KPI Stat Cards & High-CTR Highlight Arrow
canvas.add_stat_card(
    pos=(680, 380),
    value="0.4ms",
    label="Draw Latency",
    delta="10x Faster",
    accent_color=(0, 229, 255),
)
canvas.add_curved_arrow(
    start=(880, 270),
    end=(790, 370),
    color=(255, 215, 64),
    width=5.0,
)
canvas.add_emphasis_ring(center=(790, 420), radius=50, color=(0, 229, 255))

# Export to PNG, WebP, or JPG
canvas.export("thumbnail.png")

# 6. Batch A/B Testing Generator
def sample_builder(c, variant):
    c.set_gradient_background((10, 16, 28), (4, 7, 14))
    c.add_headline(variant["title"], pos=(80, 120), size=48)

generate_thumbnail_variants(
    sample_builder,
    [{"title": "Variant A", "name": "thumb_a"}, {"title": "Variant B", "name": "thumb_b"}],
    output_dir="thumbnails_ab/",
)
```

---

## 19. Media & Web Deliverables: Lottie (JSON), Animated SVG & GIF (`engine.media`)

The engine provides native, 100% permissive zero-dependency builders and scene exporters for web, mobile, documentation, and design tool formats.

### 19.1 Dedicated Vector Lottie Engine (`LottieProject` / `.json` / `.lottie`)
Constructs 100% resolution-independent, pure vector Lottie/Bodymovin JSON animations and dotLottie archives for Web (`lottie-web`), iOS, Android, Figma, and Telegram. Files are guaranteed lightweight (< 50 KB) with zero raster bloat.

```python
from engine.lottie import LottieProject, create_success_checkmark

# 1. Custom Vector Micro-Animation with Trim Paths & SVG:
lottie = LottieProject(width=500, height=500, fps=60, duration_frames=60, name="PulseIcon")
layer = lottie.add_shape_layer("PulsingBadge")
layer.set_position(250, 250)

# Vector Circle with Trim Path (animated outline draw):
layer.add_circle(radius=80, fill_color=None, stroke_color=(0, 229, 255), stroke_width=6)
trim = layer.add_trim_path(start=0.0, end=0.0)
trim.animate_end([(0, 0.0), (35, 100.0)], ease="easeOut")

# Embed and animate SVG vector paths directly:
layer.add_svg_path("M 10 20 L 50 20 C 60 20 70 30 70 40 Z", fill_color=(255, 216, 64), center=True)

# Keyframed spring scale and opacity:
layer.animate_scale([(0, (80, 80)), (35, (115, 115)), (50, (100, 100))], ease="spring")
layer.animate_opacity([(0, 80), (30, 100), (60, 80)], ease="easeInOut")

# Exports both JSON and compressed dotLottie archives:
lottie.save("pulse_icon.json")
lottie.save_dotlottie("pulse_icon.lottie")

# Launch instant interactive browser preview:
# lottie.preview()

# 2. Turnkey UI Micro-Animation Templates:
checkmark = create_success_checkmark(size=300, circle_color=(0, 220, 130))
checkmark.save("checkmark.json")
checkmark.save_dotlottie("checkmark.lottie")
```

### 19.2 Standalone Animated SVGs (`AnimatedSVG` / `.svg`)
Produces W3C-compliant Animated SVG files with SMIL vector transformations and embedded CSS3 `@keyframes`. Plays in all modern browsers without JavaScript.

```python
from engine.media import AnimatedSVG

svg = AnimatedSVG(width=600, height=600, duration=3.0, loop=True, bg_color=(12, 18, 32))
r_id = svg.add_rect(x=200, y=200, width=200, height=200, rx=20, stroke=(0, 229, 255), stroke_width=2)
c_id = svg.add_circle(cx=300, cy=300, r=60, fill=(255, 215, 64))
svg.add_text("GRIDNUM", x=300, y=450, font_size=24, fill=(255, 255, 255), anchor="middle")

svg.animate_transform(r_id, transform_type="rotate", values=["0 300 300", "360 300 300"], dur=3.0)
svg.animate_attribute(c_id, attribute_name="r", values=["50", "80", "50"], dur=3.0)
svg.save("interactive_badge.svg")
```

### 19.3 Optimized Animated GIFs (`GIFExporter` / `.gif`)
Compiles animation frames directly from Skia surfaces, NumPy RGBA arrays, or scene renders into optimized animated GIFs with adaptive median-cut palette quantization (up to 256 colors per frame) and configurable playback speed:

```python
from engine.media import GIFExporter

exporter = GIFExporter(fps=20, loop=0, max_colors=256)
for frame_surface in my_frames:
    exporter.add_frame(frame_surface)
exporter.save("animation.gif")
```

### 19.4 Scene Exporters & CLI Flags (`--still`, `--gif`, `--web`)
Any `GameScene` can be exported directly into a still frame, an Animated GIF, or an interactive HTML5 player bundle. For vector PDF documents, PowerPoint presentations, Lottie JSON, or Animated SVGs, use their dedicated builders (`PDFDocument` / `PDFCarousel`, `SlideDeck`, `LottieProject`, `AnimatedSVG`) directly:
```bash
# Export a single still PNG frame:
python scene_1.py --still 60

# Export scene animation as optimized Animated GIF:
python scene_1.py --gif

# Export scene as Interactive Browser Player Bundle (HTML5 / WebAssembly):
python scene_1.py --web
python scene_1.py --html
python scene_1.py --wasm
```
Or programmatically:
```python
scene.render_still("frame.png", frame_idx=60)
scene.render_gif("animation.gif", fps=20, max_frames=60)

# Interactive HTML5 / Wasm Player Bundle:
from engine.media.web_player import export_scene_to_web_bundle
export_scene_to_web_bundle(scene, "interactive_player.html", fps=30, theme="onedark")
```

### 19.5 Interactive Browser Player Bundle (`engine.media.web_player`)
Compiles scenes into standalone, zero-dependency, hardware-accelerated HTML5 / WebAssembly player applications with:
* **Interactive Timeline Scrubber**: Hover timestamp previews, bidirectional frame scrubbing, jump-to-keyframe.
* **Variable Playback Speed**: 0.25x, 0.5x, 1.0x, 1.5x, 2.0x.
* **Interactive Zoom & Pan**: Mouse wheel zoom (0.5x - 4.0x) and drag-panning when inspecting dense technical diagrams.
* **Real-time GPU Visual Filters**: Sliders for Brightness, Contrast, Saturation, and Dark/Light mode color inversion.
* **Instant Frame Snapshotting**: One-click download of the current frame at native resolution as PNG.
* **Embed Snippet Generator**: One-click copy of responsive `<iframe>` code snippet for embedding in Webflow, WordPress, Docusaurus, or LMS.
* **Programmatic JavaScript / Wasm API**: Exposes `window.AntigravityPlayer` (`play()`, `pause()`, `seek()`, `setSpeed()`, `onFrame(index, sec)`).

---

## 20. Unified GameScene Export Pipeline (`engine.export` & `GameScene.export()`)

`engine.export` provides a polymorphic Strategy/Registry pipeline for `GameScene` outputs (`video`, `still`, `gif`, `web`):

```python
from engine.export import ExportRegistry, ExportResult

# Polymorphic extension detection:
res = scene.export("hero.mp4")    # VideoSceneExporter
res = scene.export("badge.gif")   # GIFSceneExporter
res = scene.export("photo.png")   # StillSceneExporter
res = scene.export("player.html") # WebPlayerSceneExporter (Interactive HTML5/Wasm)

# Inspect structured result dataclass:
print(res.path)          # Output file path
print(res.file_size_kb)  # File size in KB
print(res.frame_count)   # Rendered frame count
print(res.duration_sec)  # Animation duration in seconds
print(res.resolution)    # (width, height)
```

### Supported `GameScene` Formats & File Extensions

| Format Name | Supported Extensions | Strategy Class | Description |
| :--- | :--- | :--- | :--- |
| **`video`** | `.mp4`, `.mov`, `.mkv`, `.webm` | `VideoSceneExporter` | Master production video render via hardware/CPU FFmpeg |
| **`still`** | `.png`, `.jpg`, `.jpeg`, `.webp` | `StillSceneExporter` | Subpixel still frame photo with ModernGL shaders |
| **`gif`** | `.gif` | `GIFSceneExporter` | Optimized Animated GIF with adaptive 256-color palette |
| **`web`** | `.html`, `.htm`, `.web` | `WebPlayerSceneExporter` | Interactive HTML5 browser player bundle |

---

## 21. Animated Syntax-Highlighted Code Component (`CodeBlock`)

The `CodeBlock` class provides studio-grade, GPU-accelerated code presentations and programming explainers. It features full lexical tokenization via Pygments, curated dark themes, macOS window chrome, progressive line reveals, typewriter animations, and focused line highlighting with non-focused line dimming.

```python
from engine.ui import CodeBlock

code = """def quicksort(arr: list) -> list:
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)"""

# 1. Instantiate CodeBlock
code_block = CodeBlock(
    code=code,
    lang="python",              # python, rust, cpp, ts, js, go, bash, etc.
    title="quicksort.py",       # Window header title
    font_size=22,               # Logical 1080p font size (never pre-scale!)
    theme="onedark",            # onedark, dracula, github-dark, monokai, or dict
    line_numbers=True,          # Gutter with line numbers
    window_chrome=True,         # macOS red/yellow/green buttons + title bar
    glow=True,                  # Ambient outer halo
)

# 2. Position via standard Rect layout
code_block.get_rect(center=(960, 540))

# 3. Dynamic Animation & Focus Control in draw(f)
def draw(self, f):
    # Single line spotlight
    code_block.focus_line(4)

    # Multi-line contiguous spotlight (unified luminous vector bar with zero breaks)
    # code_block.set_highlights([5, 6, 7])

    # Smooth animated highlight gliding (Hermite smoothstep interpolation)
    # code_block.interpolate_highlights(4, [5, 6, 7], progress=min(1.0, f / 30.0))

    # Animate typewriter character typing (0.0 to 1.0) with glowing blinking cursor
    code_block.set_typewriter(min(1.0, f / 60.0))

    # Or animate progressive line reveals
    # code_block.set_reveal(min(1.0, f / 45.0))

    # Direct rendering to scene screen
    code_block.draw(self.screen)
```

### Studio-Grade Line Highlighting Subsystem
* **Continuous Block Consolidation**: Contiguous lines (e.g. `[5, 6, 7]`) are consolidated into a single contiguous block. The left accent bar is rendered as a unified vertical pill with zero notch breaks or hourglass indentations.
* **Directional Spotlight Gradient**: The background highlight features a 4-stop horizontal linear gradient wash (`BlendMode.kSrcOver`) fading from the left accent edge across the line, framed by delicate micro-sheen border hairlines.
* **4-Tier Luminous Vector Accent Bar**: The left indicator utilizes the engine's 4-tier synthesis pattern: Outer Aura (blur 5.0) -> Mid Glow (blur 1.8) -> Crisp Core Bar (4px wide, 2px radius) -> Specular Centerline Glint.
* **Optical Vertical Centering**: Text glyphs and gutter numbers are mathematically centered within each line height slot, eliminating baseline drift and banner clipping.
* **Synchronized Gutter Dimming**: Highlighted line numbers illuminate boldly at 100% in the accent color, while unfocused line numbers dim synchronously with unfocused code text (`dim_opacity`).
* **Continuous & Interpolated Gliding**: Supports `set_highlight_range(start_f, end_f)` and `interpolate_highlights(from_lines, to_lines, progress)` for silky smooth spring/slide transitions between lines.

### Themes Available

* **`"onedark"`** (Atom One Dark): Slate background `(40, 44, 52)`, magenta keywords, cyan functions, gold classes, green strings.
* **`"dracula"`** (Dracula): Purple/pink background `(40, 42, 54)`, hot pink keywords, neon green functions, cyan classes, soft yellow strings.
* **`"github-dark"`** (GitHub Dark): Dark slate `(13, 17, 23)`, coral red keywords, violet functions, orange classes, light blue strings.
* **`"monokai"`** (Monokai): Olive charcoal `(39, 40, 34)`, vivid magenta keywords, lime green functions, cyan classes, amber decorators.
* **Custom Theme Dictionary**: Pass any dict with keys `"background"`, `"text"`, `"keyword"`, `"function"`, `"string"`, `"number"`, `"comment"`, `"border"`, `"glow"`.

### Resolution Auto-Scaling Contract
`CodeBlock` adheres strictly to the canonical 1080p logical coordinate system. You configure font size, box padding, line heights, and coordinates as logical values (`font_size=22`, `get_rect(center=(960, 540))`). When passed to `code_block.draw(self.screen)`, the block automatically discovers `self.screen.scene.scale` and applies a high-fidelity Skia subpixel affine transformation to coordinates, radii, and text metrics without requiring any manual `* sc` math. It renders with identical relative proportions and zero cropping in SD (480p), HD preview (720p), FHD render (1080p), 2K (1440p), and 4K (2160p).

---

## 22. Interactive Player Live Hot-Reload Watcher Mode (`--watch` / `-W`)

The interactive preview player (`-p` / `--preview`) includes a hot-reloading watcher engine. When enabled with `--watch` or `-W`, the player monitors the scene's source code file on disk:

```bash
# Launch preview with live hot-reloading watcher:
python my_scene.py --preview --watch

# Short flags alias:
python my_scene.py -p -W
```

### Key Capabilities

1. **Zero-Restart Iteration**: When you edit and save your scene script in VS Code, Sublime, or PyCharm, the player automatically re-imports the updated Python module in $<20\text{ ms}$.
2. **Playback Frame Preservation**: The player preserves your current frame scrubber position and play/pause state. You don't have to restart playback or scrub back to where you were!
3. **Crash Protection**: If a code change contains a Python syntax error or typo, the player displays a visual `RELOAD ERR` toast without crashing the player, allowing you to fix the typo and save again.
4. **Manual Hot-Reload**: Pressing **`F5`** or **`Ctrl + R`** anytime inside the player triggers an immediate full module reload and cache flush even when `--watch` is not passed on the CLI.

---

## 23. Engine High-Performance Architecture & Rendering Acceleration

The Google Skia and ModernGL engine includes automated caching, zero-copy pipelines, and profiling tools to ensure rendering is fast:

### 23.1 Automated Card & Surface Caching (`render_sdf_card`)
- **Root Bottleneck Solved**: Software CPU Gaussian blurs (`skia.MaskFilter.MakeBlur`) on large surfaces (500×700) consume ~40–60 ms per pass. Recomputing them every frame burns 200–400 ms per frame.
- **Engine Guarantee**: `render_sdf_card()` maintains an automated, hardware-aligned surface snapshot cache keyed by card geometry, colors, padding, and blur width.
- **Performance**:
  - Uncached first frame: ~110 ms
  - Cached frames (`copy=True`): **~0.6 ms** (180× speedup)
  - Direct canvas blit (`canvas=canvas`): **~0.05 ms** (2,200× speedup)
- **Zero Breaking Changes**: Scenes calling `render_sdf_card()` or `self.ui._render_sdf_card()` inside `draw()` are automatically intercepted and served cached snapshots with zero code changes.

### 23.2 Zero-Copy & Premultiplied GPU Readback (`Surface.from_bytes`)
- `Surface.from_bytes()` supports native premultiplied alpha (`alpha_type="premul"`) and zero-copy references (`copy=False`).
- Bypasses software alpha-premultiplication and color-channel conversion on 2+ million pixels, reducing 1080p frame readbacks from **278 ms down to < 2.8 ms**.
- ModernGL 3D renderers (`GL3DRenderer`) and post-processing passes pipeline pixels directly into Skia canvases without CPU stalling.

### 23.3 Procedural Multi-Process Chunk Preroll Bypass
- For parallel chunk rendering (`--workers auto` or `-w N`), procedural and keyframed scenes default to `requires_simulation_preroll = False`.
- Worker chunk processes skip redundant evaluation loops (`for f in range(start_frame): draw(f)`), rendering immediately from their designated start frame.

### 23.4 Per-Frame Diagnostics & Benchmarking (`--benchmark` / `--profile`)
Run any scene with `--benchmark` to profile real-time frame generation:
```bash
python scene_1.py --preview --benchmark
python scene_1.py --render --benchmark
```
- Logs per-frame draw timings and alerts when any frame exceeds 100 ms budget:
  ```
  [Perf Alert] Frame  850 took 18.2ms (>100ms budget: OK).
  ```

### 23.5 CLI Production Speed Matrix
| Intent | Command | Target FPS / Speed |
| :--- | :--- | :--- |
| **Instant Live Preview & Scrub** | `python scene.py --preview` (or `-p`) | 60+ FPS |
| **Ultra-Fast Draft (480p)** | `python scene.py -p --sd` | 120+ FPS |
| **Rapid Iteration Draft (720p)** | `python scene.py -p --hd` | 90+ FPS |
| **Fastest 1080p Video File Export** | `python scene.py --fhd --preset ultrafast` | 60+ FPS |
| **Multi-Core Production Render** | `python scene.py --fhd --workers auto` | Parallel 8–16 cores |

---

## 24. Agentic Architecture & Declarative Spec Synthesis (`engine.agents`)

The engine provides a first-class declarative AI synthesis platform enabling autonomous LLM agents, CI/CD pipelines, and web applications to generate production deliverables without writing or executing raw Python code.

### 24.1 Architecture Overview
Instead of having an LLM generate brittle Python scripts with import errors and syntax hallucinations, the AI agent outputs structured JSON/YAML specs conforming to standardized JSON Schemas in `engine/agents/schemas/`. The engine deterministically compiles the spec into vector and raster deliverables.

```
┌────────────────────────────────┐
│   AI Agent / LLM Output        │
│   (Declarative JSON / YAML)    │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│  Headless Structural Validator │ ◄── Invariant verification & pre-flight checks
│  (engine.agents.validator)     │     (Self-healing repair diagnostics)
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│  Universal Spec Compiler       │
│  (engine.agents.spec_compiler) │
└───────┬───────┬────────┬───────┘
        │       │        │
        ▼       ▼        ▼
     Presentation    Document & Carousel    Graphics & Mockups    Lottie Vectors
     (.pptx / .pdf)       (.pdf / PNGs)        (.png / .webp)     (.json / .lottie)
```

### 24.2 Declarative JSON Schemas (`engine/agents/schemas/`)
- **`presentation.json`**: Slide deck definition supporting 13 slide layouts, 7 themes, and 300+ DPI Typst math.
- **`document.json`**: Technical whitepaper and report specification supporting multi-column grids, callouts, data tables, and equations.
- **`carousel.json`**: Multi-page LinkedIn (4:5) and Instagram swipe carousels with progress bars and CTA cards.
- **`graphic.json`**: Marketing thumbnail and banner canvas with procedural macOS, browser, iPhone, and MacBook mockups.
- **`lottie.json`**: Micro-animation compositions with keyframed trim paths, repeaters, and UI templates.

### 24.3 Python API Reference

```python
from engine.agents import (
    compile_spec,
    validate_spec,
    validate_and_compile,
    detect_deliverable_type,
    ValidationResult,
    CompilationResult,
)

# 1. Structural Pre-Flight Validation
val_result: ValidationResult = validate_spec(spec_dict)
if not val_result.is_valid:
    print(val_result.format_markdown())

# 2. Universal Compilation
output_path: str = compile_spec(spec_dict, output_path="output.pptx")

# 3. Autonomous Validate & Compile with Self-Healing Feedback
comp_result: CompilationResult = validate_and_compile("spec.json", output_path="final.pdf")
if not comp_result.success:
    # Formatted repair prompt block ready for LLM re-prompting
    print(comp_result.format_feedback())
```

### 24.4 Autonomous Self-Healing Diagnostics
When compilation or validation encounters an error (e.g. unknown mathematical identifier in Typst, missing slide type, unclosed brackets), `validate_and_compile()` produces an autonomous **Agent Repair Block**:
```
❌ AGENT REPAIR REQUIRED: Compilation Failed for DOCUMENT
══════════════════════════════════════════════════════════════════════
Structural Validation Failures:
  • Slide #2 ('metrics') contains no metric cards.

Runtime Compilation Error:
  ValueError: Block #4 ('math') missing 'equation' expression.

Suggested Autonomous Repair Patch:
```json
{
  "deliverable": "document",
  "blocks": [...]
}
```
══════════════════════════════════════════════════════════════════════
```
Injecting this output directly into the LLM context allows autonomous agents to achieve zero-human-intervention self-healing loops.

### 24.5 CLI Command Center

```bash
# Compile any JSON/YAML spec to its target deliverable
python -m engine.agents.spec_compiler my_deck.json -o presentation.pptx
python -m engine.agents.spec_compiler whitepaper.json -o technical_report.pdf
python -m engine.agents.spec_compiler thumb_spec.json -o thumbnail.png
python -m engine.agents.spec_compiler spinner.json -o loader.lottie

# Headless Validation & Self-Healing Runner
python -m engine.agents.validator spec.json
python -m engine.agents.validator spec.json --validate-only
python -m engine.agents.validator spec.json --strict -o output.pdf
```

### 24.6 Deliverable Rules Directory (`.agents/rules/deliverables/`)
For agents operating in code generation mode, deliverable-specific rulebooks are stored in `.agents/rules/deliverables/`:
- `video.md`: 4K/60fps video animation, timeline choreography, and kinetic typography.
- `presentation.md`: Dual OpenXML PowerPoint & 16:9 Typst vector slides.
- `document.md`: Publication-grade A4/Letter whitepapers, executive briefs, and reports.
- `carousel.md`: LinkedIn & Instagram 4:5 / 1:1 multi-page swipe documents.
- `graphic.md`: High-CTR YouTube thumbnails, banners, and procedural mockups.
- `lottie.md`: Bodymovin vector JSON and dotLottie 2.0 archives (< 15 KB).

---

## 25. Decoupled AI Macro Factories & Multi-Deliverable CLI Center

The engine exposes decoupled, high-level factory functions and a unified terminal CLI center (`python -m engine`) allowing AI agents and human creators to generate agency-grade assets from simple commands.

### 25.1 Unified Terminal CLI (`python -m engine`)

```bash
# 1. Presentations (OpenXML PowerPoint & 16:9 PDF Slides)
python -m engine deck "Quarterly Infrastructure Review" --theme midnight --open
python -m engine deck "Series A Pitch" --template client_brand.pptx -o pitch.pptx

# 2. Technical Documents & Research Whitepapers (A4 Vector PDF)
python -m engine doc "Autonomous Agents Specification" --theme corporate --paper a4 --open

# 3. Social Media Carousels (LinkedIn 4:5 PDF & Instagram Images)
python -m engine carousel "5 System Design Principles" --brand "AI ARCHITECTURE" --open

# 4. Marketing Graphics & YouTube Thumbnails (1280x720 PNG)
python -m engine graphic "WHY RUST WON" --badge "BENCHMARK 2026" --open

# 5. Vector Micro-Animations (dotLottie / Bodymovin JSON)
python -m engine lottie "PaymentSuccess" --template success_checkmark --open

# 6. Motion Graphics Explainer Video (60 FPS ModernGL / Skia)
python -m engine video "Self-Attention Mechanism" --preview

# 7. Universal Spec Compiler & Validator
python -m engine compile spec.json -o presentation.pptx --open
python -m engine validate spec.json
```

### 25.2 Python Macro Factories (Zero-Shot Synthesis)

```python
# 1. Presentation Deck Factory
from engine.presentation import create_deck
deck = create_deck("Distributed Consensus", theme="midnight")
deck.export_pptx("consensus.pptx")

# 2. Whitepaper Factory
from engine.documents import create_whitepaper
doc = create_whitepaper("Quantum Error Correction", paper="a4")
doc.save("whitepaper.pdf")

# 3. Social Carousel Factory
from engine.documents import create_carousel
car = create_carousel(headline="5 Laws of Resilient Microservices")
car.save("carousel.pdf")

# 4. Marketing Graphic Factory
from engine.graphics import create_marketing_graphic
canvas = create_marketing_graphic(headline="WHY RUST WON", badge="BENCHMARKS")
canvas.save("thumbnail.png")

# 5. Vector Micro-Animation Factory
from engine.lottie import create_ui_animation
anim = create_ui_animation("success_checkmark", size=300)
anim.save_dotlottie("success.lottie")

# 6. Motion Explainer Video Factory
from engine.scene import create_motion_explainer
SceneCls = create_motion_explainer("Attention Explained", duration_sec=10)
SceneCls.run() # or SceneCls.render_video("explainer.mp4")
```

---

## 26. Universal Client Brand Color Architecture & Design Tokens

Every commercial client and internal production channel in the engine operates under a unified, scalable design token architecture located at `clients/<client_name>/_brand/palette.py` (scaffolded from `clients/_template/_brand/palette.py`).

The engine enforces a non-restrictive, highly structured color system used by modern enterprise design systems (Apple, Stripe, Linear, Material 3): colors are never limited, but they strictly adhere to architectural roles and perceptual contrast rules.

### 26.1 The 5-Tier Semantic Token Hierarchy

```python
# 1. Surfaces & Spatial Elevation (60% Canvas Baseline)
COLOR_BG_VOID        = (8, 12, 22)        # Deepest canvas void (tinted obsidian)
COLOR_BG_DARK        = (12, 16, 28)       # Primary canvas background
COLOR_BG_SURFACE     = (16, 22, 36)       # Primary layout panels & workspace baseline
COLOR_BG_CARD        = (22, 30, 48)       # Glassmorphism cards & elevated containers
COLOR_BG_ELEVATED    = (28, 38, 60)       # Floating HUDs, tooltips, and inspector panels
COLOR_BORDER         = (42, 56, 84)       # Standard container border strokes
COLOR_BORDER_HOT     = (0, 210, 255)      # Highlighted / active element border

# 2. Brand Identity Accents (10% Focus Chromatic Energy)
COLOR_BRAND_PRIMARY   = (0, 229, 255)     # Hero signature accent (Electric Cyan)
COLOR_BRAND_SECONDARY = (54, 98, 246)     # Secondary harmonic accent (Royal Indigo)
COLOR_BRAND_TERTIARY  = (168, 85, 247)    # Supporting depth chromatic accent (Violet)
COLOR_ACCENT_GOLD     = (255, 215, 64)    # Milestones, stars, and callout badges

# 3. Semantic Feedback & Diagnostics
COLOR_SUCCESS        = (52, 211, 153)     # Positive verification / success green
COLOR_WARNING        = (251, 191, 36)     # Caution / intermediate states / amber
COLOR_ALERT          = (248, 113, 113)    # Warnings / negative outcomes / magnetic red
COLOR_INFO           = (56, 189, 248)     # Explanatory annotations / sky blue

# 4. Hierarchical Typography Tokens (Perceptual Contrast Hierarchy)
COLOR_TEXT_HERO      = (255, 255, 255)    # Hero titles & primary callouts (100% white)
COLOR_TEXT_TITLE     = (240, 245, 255)    # Section headlines (ice-tinted white)
COLOR_TEXT_PRIMARY   = (240, 245, 255)    # Universal headline alias
COLOR_TEXT_BODY      = (215, 226, 245)    # Paragraph copy, documentation, and math
COLOR_TEXT_MUTED     = (135, 155, 185)    # Subtitles, captions, metadata, and axes
COLOR_TEXT_FAINT     = (78, 96, 124)      # Blueprint grid labels & watermark ticks

# 5. Mathematical & Multi-Asset Visualization Ramps
RAMP_PRIMARY = [COLOR_BRAND_PRIMARY, COLOR_BRAND_SECONDARY, COLOR_BRAND_TERTIARY]
RAMP_HEATMAP = [COLOR_BG_VOID, COLOR_BRAND_SECONDARY, COLOR_BRAND_PRIMARY, COLOR_ACCENT_GOLD]
```

### 26.2 The 60-30-10 Spatial Balance Rule

To maintain broadcast-grade visual elegance across 4K motion scenes, thumbnails, and presentations:
1. **60% Dominant Canvas Void**: The root background and deep atmospheric volume. In dark mode, modern brands use **tinted voids** (e.g., `#080C16` deep navy obsidian rather than flat `#000000`, giving optical depth).
2. **30% Structural Neutrals**: Cards, panels, coordinate blueprint lattices, table structures, and body typography.
3. **10% High-Energy Accents**: The signature hero color (e.g., electric cyan, neon magenta, vivid gold) reserved for focal points, keyframe milestones, active states, and glowing singularities.

### 26.3 Multi-Tier Luminous Vector Synthesis (For Motion & Skia)

When rendering luminous symbols, outer borders, or glowing graph lines in Skia, use 4-tier vector synthesis to ensure maximum vibrancy and zero pixelation across downscales:

```python
# 1. Soft Atmospheric Bloom
canvas.drawPath(path, skia.Paint(
    AntiAlias=True,
    Color=skia.Color(COLOR_BRAND_PRIMARY[0], COLOR_BRAND_PRIMARY[1], COLOR_BRAND_PRIMARY[2], 120),
    StrokeWidth=24.0 * scale,
    Style=skia.Paint.kStroke_Style,
    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0 * scale)
))

# 2. Focused Radiant Aura
canvas.drawPath(path, skia.Paint(
    AntiAlias=True,
    Color=skia.Color(COLOR_BRAND_PRIMARY[0], COLOR_BRAND_PRIMARY[1], COLOR_BRAND_PRIMARY[2], 220),
    StrokeWidth=14.0 * scale,
    Style=skia.Paint.kStroke_Style,
    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.5 * scale)
))

# 3. Solid Chroma Core Line
canvas.drawPath(path, skia.Paint(
    AntiAlias=True,
    Color=skia.Color(COLOR_BRAND_PRIMARY[0], COLOR_BRAND_PRIMARY[1], COLOR_BRAND_PRIMARY[2], 255),
    StrokeWidth=4.5 * scale,
    Style=skia.Paint.kStroke_Style
))

# 4. Pure Platinum White Centerline (Pin-Sharp Clarity)
canvas.drawPath(path, skia.Paint(
    AntiAlias=True,
    Color=skia.Color(240, 250, 255, 245),
    StrokeWidth=1.8 * scale,
    Style=skia.Paint.kStroke_Style
))
```

### 26.4 Multi-Deliverable Ingestion Pipeline

All engine subsystems ingest client tokens through standardized interfaces:

```python
# 1. Presentations (SlideDeck)
from clients.gridnum._brand.palette import CLIENT_PALETTE
deck = SlideDeck(title="Quarterly Review", client_palette=CLIENT_PALETTE)

# 2. Documents (Typst PDF Whitepaper)
from clients.gridnum._brand.palette import COLOR_BG_VOID, COLOR_BRAND_PRIMARY, COLOR_TEXT_PRIMARY, to_hex
doc = TypstDocument(
    theme_color=to_hex(COLOR_BRAND_PRIMARY),
    bg_color=COLOR_BG_VOID,
    text_color=COLOR_TEXT_PRIMARY
)

# 3. Motion Scenes (GameScene / Surface)
from clients.gridnum._brand.palette import COLOR_BG_DARK, COLOR_BG_CARD, COLOR_BORDER
class MyScene(GameScene):
    def __init__(self):
        super().__init__(bg_color=COLOR_BG_DARK)
    
    def draw_frame(self):
        self.draw_card(rect=(100, 100, 400, 250), bg_color=COLOR_BG_CARD, border_color=COLOR_BORDER)
```

---

## 27. Vox Visual Journalism & Cartography Subsystem (`engine.ui`, `engine.maps`, `engine.camera.tabletop`)

The engine provides a broadcast-grade visual journalism and investigative documentary subsystem replicating the production quality of **Vox ("Atlas", "Borders", "Missing Chapter")**, The New York Times Visual Investigations, and Johnny Harris explainers.

### 27.1 Architecture & Core Components

```
engine/
├── ui/                       # Chisel-tip highlighters, redaction bars, archival stamps, dossier sheets, photo cutouts
├── maps/                     # Spherical Mercator & Equirectangular vector cartography, hotspot polygons, route arcs
├── camera/
│   └── tabletop.py           # 2.5D perspective desk camera with inertial spring damping and 3x3 matrix mapping
└── environment/              # PaperBackground (newsprint, parchment, editorial dark, cream fiber noise)
```

### 27.2 Document & Archival Inspector Toolkit (`engine.ui`)

#### 1. Chisel-Tip Highlighter Pen (`draw_highlighter_stroke`)
Simulates authentic translucent fluorescent marker ink sweeping across text. Uses `skia.BlendMode.kMultiply` so underlying printed black document text remains 100% crisp, dark, and legible beneath the ink.

```python
# Scene method (logical 1080p coordinates)
self.draw_highlighter_stroke(
    rect=(200, 300, 450, 26),
    progress=1.0,           # Animated sweep progress [0.0 - 1.0]
    color="yellow",         # Preset ("yellow", "cyan", "coral", "mint", "amber") or RGB tuple
    alpha=0.78,
    chisel_angle_deg=0.0,   # Clean vertical ends (default 0.0; set > 0 for angled marker tip)
    wet_ink=True            # Organic ink bleeding at start/end
)
```

#### 2. Sharpie Marker Redaction Censorship (`draw_redaction_bar`)
Simulates declassified government document censorship with organic rounded marker strokes.

```python
self.draw_redaction_bar(
    rect=(200, 350, 380, 24),
    progress=1.0,
    color=(16, 18, 22),
    alpha=1.0,
    jitter=True
)
```

#### 3. Vintage Archival Rubber Stamps (`draw_archival_stamp`)
Renders authentic government and legal rubber stamps with double-stroke border frames, slanted rotation angles, and distressed grunge aesthetics.

```python
# Presets: 'DECLASSIFIED', 'TOP SECRET', 'CONFIDENTIAL', 'EXHIBIT A', 'RESTRICTED', 'VERIFIED'
self.draw_archival_stamp(
    text="DECLASSIFIED",
    pos=(800, 260),
    angle_deg=-12.0,        # Slanted stamp angle
    size=26.0,
    alpha=0.92
)
```

#### 4. Physical Document Sheets & Folders (`draw_document_sheet` & `get_document_line_rect`)
Draws tactile physical parchment dossiers and memo sheets featuring an authentic corner fold flap, 2-tier elevated drop shadows, technical classification headers, and multiline body typography.

To highlight or redact any line with mathematical optical centering and exact line-width matching:
```python
from engine.ui import get_document_line_rect

doc_rect = (150, 120, 750, 840)
doc_lines = [
    "TOP SECRET // SPECIAL ACCESS REQUIRED",
    "SUBJECT: Geopolitical maritime monitoring across strategic straits.",
    "Satellite reconnaissance indicates heightened shipping density.",
]

self.draw_document_sheet(
    rect=doc_rect,
    title="DECLASSIFIED MEMORANDUM 1984",
    subtitle="NATIONAL SECURITY ARCHIVE",
    body_lines=doc_lines,
    paper_color=(248, 246, 240),
    corner_fold=True,
    shadow=True
)

# Automatically computes the bounding box centered over Line 1 with a slight padding margin
hl_rect = get_document_line_rect(doc_rect, 1, doc_lines, pad_horiz=6.0, height=20.0)
self.draw_highlighter_stroke(hl_rect, progress=1.0, color="yellow")
```

#### 5. Archival Photo Cutouts (`draw_photo_cutout`)
Renders archival photographs with elevated paper drop shadows, optional white or yellow sticker contour borders, and subtle documentary rotation. Accepts `skia.Image`, `Surface`, numpy arrays, or file paths.

```python
self.draw_photo_cutout(
    image=photo_surface,
    pos=(1200, 400),
    size=(320, 240),
    sticker_border=4.0,
    border_color=(255, 255, 255),
    rotation_deg=4.5
)
```

---

### 27.3 Tactile Paper & Newsprint Surfaces (`PaperBackground`)

Replaces generic dark voids with tactile, living paper surfaces featuring warm off-white tones, subtle edge aging vignettes, technical registration crosshairs, and optional dot matrices.

```python
# Available presets: 'newsprint', 'parchment', 'editorial_dark', 'clean_cream'
self.draw_paper_background(
    preset="newsprint",
    vignette=True,
    vignette_intensity=0.22,
    crosshairs=True,
    dot_grid=False
)
```

---

### 27.4 Vector Geopolitical Cartography (`engine.maps`)

Vector cartography engine featuring Spherical Mercator and Equirectangular projections, embedded continents and geopolitical hotspot polygons (`TWN`, `UKR`, `PAN`), great-circle arced routes, and billboard callouts.

#### 1. Base Cartographic Map (`draw_cartographic_map`)
```python
self.draw_cartographic_map(
    center_lat=20.0,
    center_lon=120.0,
    zoom=2.5,
    ocean_color=(232, 238, 245),
    land_color=(248, 246, 240),
    border_color=(205, 200, 190),
    graticule=True,
    projection="mercator"
)
```

#### 2. Strategic Hotspot Highlighting (`draw_country_highlight`)
Highlights strategic territories with elevated 3D drop shadows and editorial fill:
```python
self.draw_country_highlight(
    country_code="TWN",     # Presets: 'TWN' (Taiwan), 'UKR' (Ukraine), 'PAN' (Panama Canal)
    center_lat=20.0,
    center_lon=120.0,
    zoom=2.5,
    fill_color=(254, 240, 138),  # Bold editorial yellow
    border_color=(234, 179, 8),
    border_width=2.5
)
```

#### 3. Great-Circle Arced Transit Corridor (`draw_geo_route`)
Renders flight paths, shipping lanes, and military corridors with animated progress, dashed strokes, moving arrowheads, and HUD tags:
```python
self.draw_geo_route(
    start_lat_lon=(22.3, 114.1),   # Hong Kong
    end_lat_lon=(25.0, 121.5),     # Taipei
    progress=1.0,                  # Animated progress [0.0 - 1.0]
    center_lat=20.0,
    center_lon=120.0,
    zoom=2.5,
    color=(14, 165, 233),
    stroke_width=2.5,
    arc_height=45.0,
    dashed=True,
    arrow=True,
    label="MARITIME ROUTE ALPHA"
)
```

#### 4. Billboard Callout Pins (`draw_map_callout`)
Anchors leader lines and editorial info cards to precise geographic coordinates:
```python
self.draw_map_callout(
    lat_lon=(23.8, 121.0),
    title="TAIWAN STRAIT",
    subtitle="CHOKEPOINT (160 KM)",
    center_lat=20.0,
    center_lon=120.0,
    zoom=2.5,
    pin_color=(234, 179, 8)
)
```

---

### 27.5 2.5D "Detective Desk" Tabletop Camera Rig (`TabletopCamera`)

Simulates looking down at an investigative detective desk or light table with smooth perspective pitch, roll drift, and spring-damped target tracking.

```python
from engine.camera.tabletop import TabletopCamera

# Initialize camera
cam = TabletopCamera(
    center_x=960.0,
    center_y=540.0,
    zoom=1.0,
    pitch=18.0,      # Desk tilt angle (degrees)
    roll=-2.0        # Subtle documentary camera roll
)

# Smoothly pan to focus on a document
cam.pan_to(target_x=1200.0, target_y=600.0, zoom=1.4, pitch=22.0)

# Advance physics in render loop
cam.step(dt=1.0 / 30.0, stiffness=85.0, damping=12.0)

# Render scene layers inside tabletop perspective
with scene.tabletop_view(cam):
    scene.draw_document_sheet((400, 200, 600, 700), title="FIELD EVIDENCE")
    scene.draw_highlighter_stroke((430, 280, 400, 22), color="yellow")
    scene.draw_archival_stamp(text="CONFIDENTIAL", pos=(800, 320))
```

---

### 27.6 Static Visual Assets Studio (`GraphicCanvas`)

All Vox visual journalism tools are fully integrated into `GraphicCanvas` for YouTube thumbnails, editorial social cards, and infographics:

```python
from engine.graphics.canvas import GraphicCanvas

canvas = GraphicCanvas(preset="youtube_thumb")  # 1280x720
canvas.draw_paper_background(preset="newsprint", vignette=True, crosshairs=True)
canvas.draw_document_sheet((80, 60, 450, 600), title="CLASSIFIED REPORT")
canvas.draw_highlighter_stroke((110, 160, 320, 22), color="yellow")
canvas.draw_archival_stamp("DECLASSIFIED", pos=(420, 140))
canvas.draw_country_highlight("TWN", center_lat=23.8, center_lon=121.0, zoom=6.0)
canvas.save("output_thumbnail.png")
```

---

# 28. Broadcast-Grade Temporal Motion Blur Subsystem

The **Temporal Motion Blur Subsystem** (`engine/scene/motion_blur.py`) simulates physical $180^\circ$ rotary film shutters and digital sensor exposure integration. It eliminates stroboscopic stepping and harsh motion strobing during high-velocity camera pans, card reveals, kinetic typography, and fast vector animations.

## 28.1 Optical Physics & Mathematical Model

In cinema film cameras, the rotary shutter rotates continuously once per frame:
- **Shutter Angle** ($\theta_s \in (0^\circ, 360^\circ]$): Standard cinema shutter is $180.0^\circ$, exposing light for exactly half the frame duration ($T_{\text{exposure}} = 0.5 T$).
- **Stratified Subframe Sampling**: Light integration is computed by evaluating the scene at $S$ stratified temporal subframes $f_k$:
  $$f_k = f + \left(k - \frac{S-1}{2}\right) \times \frac{\theta_s / 360.0}{S}, \quad k \in \{0, \dots, S-1\}$$
- **Optical Weighting Curves**:
  - `gaussian` (Default): Smooth optical falloff matching digital lens dispersion ($\sigma = 0.45$). Eliminates stepping even at lower sample counts.
  - `box`: Uniform mechanical disc shutter (equal weight per sample).
  - `triangle`: Bartlett triangular window.
- **SIMD Zero-Copy Accumulation**: Samples are accumulated using native Skia `BlendMode.kPlus` additive blending on a pre-allocated canvas, achieving sub-10ms performance for 8 samples at 1080p with zero memory reallocation.

## 28.2 `MotionBlurConfig` Presets

```python
from engine.scene import MotionBlurConfig

# Preset 1: Standard Hollywood 180° Rotary Shutter (8 samples, Gaussian optical curve)
cfg = MotionBlurConfig.cinema(samples=8)

# Preset 2: Crisp 90° Sports / High-Speed Combat Shutter
cfg = MotionBlurConfig.action(samples=6)

# Preset 3: Extended 360° Dream / Trailing Light Smear Shutter
cfg = MotionBlurConfig.dream(samples=16)

# Preset 4: Ultra-fast 4-sample preview configuration
cfg = MotionBlurConfig.fast()
```

## 28.3 Enabling in `GameScene`

```python
from engine.scene import GameScene

class CinematicScene(GameScene):
    def setup(self):
        super().setup()
        # Enable 180° motion blur with 8 Gaussian subframes
        self.enable_motion_blur(
            samples=8,              # 4 for fast preview, 8 for cinema film, 16 for ultra-action
            shutter_angle=180.0,    # 180° cinema standard
            shutter_phase=0.0,      # 0.0 centered (standard), -1.0 trailing, +1.0 leading
            curve="gaussian",       # "gaussian", "box", or "triangle"
            sigma=0.45,
        )

    def draw(self, f: float):
        # f naturally flows as a continuous float during subframe sampling
        x = 100.0 + f * 40.0
        self.draw_circle(pos=(x, 540), radius=35, color=(234, 179, 8))
```

## 28.4 CLI Dispatcher & Interactive Player

Temporal motion blur is accessible directly from the command line across video rendering, still photography, and live preview:

```bash
# Render master video with 180° motion blur
python scene.py --render --blur

# Custom sample count and shutter angle
python scene.py --render --blur --samples 12 --shutter 180 --shutter-curve gaussian

# Export crystal-clear still photo with motion streak
python scene.py --still 120 --blur

# Interactive real-time preview (Press 'T' key anytime to toggle motion blur live)
python scene.py --preview --blur
```

---

# 29. Procedural Handheld Camera Drift & Physical Dynamics

The engine features a broadcast-grade 5-DOF procedural camera drift synthesizer (`engine.camera.drift`) that simulates organic human operator presence, steadicam inertial float, lens breathing, and biomechanical micro-tremors.

High-end documentary explainers (Vox, Johnny Harris, Kurzgesagt, Apple Keynotes) never leave the camera dead-still; adding continuous low-frequency drift eliminates digital stiffness and conveys physical production value.

## 29.1 Mathematical Architecture

- **Multi-Octave Fractal Brownian Motion (fBm)**: Combines primary low-frequency respiration sway ($\sim 0.2\text{--}0.4\text{ Hz}$) with subtle secondary micro-tremors ($\sim 0.8\text{--}1.2\text{ Hz}$) using non-integer lacunarity ($2.17$) to prevent harmonic resonance.
- **$C^2$ Quintic Hermite Fade**: Interpolates lattice noise with $u(t) = 6t^5 - 15t^4 + 10t^3$ ($u'(0)=u'(1)=0$, $u''(0)=u''(1)=0$), ensuring zero velocity kicks or acceleration discontinuities.
- **5 Degrees of Freedom (5-DOF)**:
  - `dx`, `dy`: Horizontal and vertical translational drift in logical pixels.
  - `dzoom`: Optical lens breathing (subtle focal length fluctuations $\pm 0.15\%\text{--}0.4\%$).
  - `dpitch`: Perspective pitch tilt wobble (degrees).
  - `droll`: Wrist rotational counter-tilt (degrees, naturally correlated with lateral sway).
- **Dynamic Velocity Damping**: When the camera executes rapid programmed translations ($>180\text{ px/s}$), drift is smoothly suppressed via a cubic Hermite envelope so it doesn't fight intentional animated paths, and breathes back in when the camera settles.

## 29.2 Curated Presets

| Preset | Amplitude | Frequency | Roll Wobble | Lens Breathing | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `"subtle"` | $\pm 3.0\text{ px}$ | $0.28\text{ Hz}$ | $\pm 0.16^\circ$ | $\pm 0.25\%$ | Vox editorial desk, declassified archives, lecture explainers |
| `"handheld"` | $\pm 7.5\text{ px}$ | $0.42\text{ Hz}$ | $\pm 0.45^\circ$ | $\pm 0.60\%$ | Cinema verité, investigative shoulder-rig, intense scenes |
| `"cinematic"` | $\pm 1.5\text{ px}$ | $0.18\text{ Hz}$ | $\pm 0.07^\circ$ | $\pm 0.12\%$ | Apple keynote, precision motorized steadicam, luxury brand |
| `"drone"` | $\pm 12.0\text{ px}$ | $0.14\text{ Hz}$ | $\pm 0.35^\circ$ | $\pm 1.00\%$ | Expansive cartographic maps, wide landscape sweeps |
| `"wobble"` | $\pm 4.5\text{ px}$ | $0.36\text{ Hz}$ | $\pm 0.28^\circ$ | $\pm 0.40\%$ | Tactile indie docu, closeups on archival evidence |

## 29.3 Code Integration

### 1. In `TabletopCamera` (2.5D Desk Perspective)
```python
from engine.camera.tabletop import TabletopCamera

cam = TabletopCamera(center_x=960, center_y=540, zoom=1.2, pitch=18.0)
cam.enable_handheld_drift(
    enabled=True,
    preset="subtle",        # "subtle", "handheld", "cinematic", "drone", "wobble"
    amplitude=1.0,          # Global multiplier on translational drift
    frequency=1.0,          # Global multiplier on sway frequency
    roll_scale=1.0,         # Multiplier on wrist roll tilt
    pitch_scale=1.0,        # Multiplier on pitch tilt
    zoom_scale=1.0,         # Multiplier on lens breathing
    seed=42,                # Deterministic PRNG seed for reproducible multi-worker rendering
)

# Render through camera: drift automatically advances with simulation time
with self.tabletop_view(cam):
    self.draw_document_sheet(...)
```

### 2. In `GameScene` (Global Scene Camera Drift)
```python
class MyDocumentaryScene(GameScene):
    def setup(self):
        super().setup()
        # Enables organic drift across both self.camera and self.tabletop_camera
        self.enable_camera_drift(preset="subtle")

    def draw(self, f: float):
        # 2D camera view automatically incorporates continuous drift
        with self.camera_view():
            self.draw_diagram(...)
```

### 3. In `Camera2D` (2D Coordinate Space)
```python
from engine.camera import Camera2D

cam2d = Camera2D(screen_w=1920, screen_h=1080)
cam2d.enable_handheld_drift(preset="cinematic")

# Query effective pose or Skia matrix
matrix = cam2d.get_matrix(time_sec=1.5)
sx, sy = cam2d.transform(world_x, world_y, time_sec=1.5)
```

---

# 30. Seamless Multi-Scene Transitions & Storyboard Orchestrator

The engine features a broadcast-grade multi-scene transition system (`engine.scene.transitions`) integrated directly into `ContinuousStoryboardScene` and `VideoProject`.

Rather than hard cuts, multi-scene video projects can execute organic cinematic transitions across overlapping frame handles, matching Hollywood and Vox editorial workflows.

## 30.1 Supported Transition Types

| Transition Name | Class | Key Parameters | Cinematic Style |
| :--- | :--- | :--- | :--- |
| `"cross_dissolve"` / `"dissolve"` | `CrossDissolveTransition` | `equal_energy=True`, `easing="smoothstep"` | Equal-energy optical luminance crossfade; prevents muddy midpoint dip. |
| `"whip_pan"` / `"swish"` | `WhipPanTransition` | `direction="left"\|"right"\|"up"\|"down"`, `max_blur_sigma=24.0` | High-velocity directional whip pan with velocity-dependent motion blur (Vox signature). |
| `"zoom_cut"` / `"portal"` | `ZoomCutTransition` | `mode="plunge"\|"pull"`, `max_scale=2.4`, `flash=True` | Plunge forward into screen center or pull back, with midpoint optical exposure flare. |
| `"dip_black"` / `"dip_white"` | `DipToColorTransition` | `color=(0, 0, 0)` or `(255, 255, 255)` | Archival fade to black or documentary flash white. |
| `"slide"` / `"push"` | `SlideTransition` | `direction="left"`, `push=True`, `shadow=True` | Physical paper document or slide card push with edge drop shadow. |
| `"glitch"` / `"strobe"` | `GlitchCutTransition` | `slices=6`, `duration_frames=8` | Forensic documentary scanline displacement strobe cut. |

## 30.2 Code Integration

### 1. Fluent Multi-Scene Project (`VideoProject`)
```python
from engine.scene import VideoProject
from my_scenes import IntroScene, MapAnalysisScene, ConclusionScene

project = VideoProject("Investigative Special", fps=30)
project.add_scene(IntroScene)
# Transition from IntroScene to MapAnalysisScene via a high-velocity 14-frame whip pan
project.add_scene(MapAnalysisScene, transition="whip_pan", transition_duration=14)
# Transition to ConclusionScene via equal-energy cross-dissolve
project.add_scene(ConclusionScene, transition="cross_dissolve", transition_duration=18)

# Interactive real-time scrubbing across all scenes and transitions
project.preview()

# Full multi-core parallel rendering to master .mp4
project.render("master_investigation.mp4")
```

### 2. Standalone Continuous Storyboard (`ContinuousStoryboardScene`)
```python
from engine.scene import ContinuousStoryboardScene

storyboard = ContinuousStoryboardScene(
    scenes=[SceneA, SceneB, SceneC],
    transitions=["whip_left", "zoom_cut"],
    transition_duration=15,  # 0.5s at 30fps
    fps=30
)

# Total frames automatically computed with overlapping handles:
# total_frames = len(SceneA) + len(SceneB) + len(SceneC) - 15 - 15
storyboard.preview()
```

---

# 31. Forensic Audio Waveforms & Wiretap Visualizers (`engine.ui.waveform`, `engine.audio`)

The engine provides broadcast-grade forensic audio visualizers for investigative journalism, declassified wiretaps, phone intercepts, interviews, and educational video essays.

## 31.1 Architecture & Dual-Mode Signal Provider

1. **Procedural Voice Cadence Synthesizer (`ProceduralVoiceSignal`)**:
   - Synthesizes natural human conversational cadence (syllables, breath pauses, vocal formants, and consonant fricatives) with zero external audio dependencies.
   - Ideal for visual-first motion graphics authoring without needing to source `.wav` files.
2. **Real Audio File Analysis (`AudioAnalyzer`)**:
   - Reads `.wav` audio files (8/16/24/32-bit PCM), calculates frame-accurate RMS amplitude envelopes, extracts FFT frequency bands with Hann windowing, and provides localized oscilloscope waveform slices.

## 31.2 Visualizer Components

### 1. Analog CRT Oscilloscope Trace (`draw_audio_waveform`)
Simulates authentic analog cathode-ray wiretap screens with multi-tier phosphor vector glow (Bloom $\to$ Aura $\to$ Core $\to$ Centerline) and zero-crossing reference graticules.

```python
self.draw_audio_waveform(
    rect=(100, 200, 700, 140),
    time_sec=self.t,
    style="oscilloscope",     # "oscilloscope", "voiceprint", or "scrubber"
    color="cyan",             # "cyan", "green", "amber", or RGB tuple
    glow=True,
)
```

### 2. Multi-Band Spectrum Equalizer (`draw_spectrum_bars`)
Renders discrete frequency equalizer bands ($16, 32, 64$ bars) with vertical linear gradient shaders and peak-hold floating caps that decay under simulated gravity.

```python
self.draw_spectrum_bars(
    rect=(100, 360, 700, 120),
    time_sec=self.t,
    num_bars=32,
    color="emerald",
    peak_hold=True,
)
```

### 3. Archival Wiretap Evidence Card (`draw_wiretap_card`)
High-level composite dossier widget for investigative documentaries (Vox style):
- Dark slate archival dossier container with drop shadow and border.
- Pulsing red/green status indicator LED (`RECORDING` / `INTERCEPT`).
- Real-time timecode display (`00:14.28 / 01:00.00`).
- Embedded live oscilloscope, voiceprint, or spectrum visualizer.
- Speaker attribution and telemetry labels.

```python
self.draw_wiretap_card(
    rect=(100, 500, 760, 180),
    time_sec=self.t,
    total_time_sec=60.0,
    title="AUDIO INTERCEPT // FREQ 142.85 MHz",
    subtitle="SOURCE: STRATEGIC MARITIME RECONNAISSANCE RELAY",
    status="RECORDING",
    style="oscilloscope",
    color="cyan",
)
```

---

# 32. Arbitrary Path-Following & Tangential Orientation (`engine.geometry.path_follower`)

The engine provides motion path guidance along arbitrary Bézier splines, flight corridors, road networks, and vector curves.

## 32.1 Architecture & Mathematical Foundations

1. **Arc-Length Parameterization**:
   Uses `skia.PathMeasure` to parameterize any curve by cumulative distance $s \in [0, L]$, guaranteeing constant-speed travel regardless of non-uniform Bézier control-point distribution.
2. **Tangential Heading & Angular Unwrapping**:
   Computes unit tangent $\vec{T}(s) = (dx/ds, dy/ds)$ and orientation angle $\theta(s) = \text{atan2}(dy, dx)$ with continuous angular unwrapping, preventing $360^\circ$ rotational flip glitches.
3. **Centrifugal Banking Tilt**:
   Measures curvature $\kappa(s) = \frac{d\theta}{ds}$ and automatically computes natural banking/roll tilt $\phi = \text{clamp}(\kappa \cdot C, -\phi_{\max}, \phi_{\max})$ as objects turn sharp corners.
4. **Comet Path Tracers & Glowing Heads**:
   Renders animated trimmed trails (`get_subpath`) with glowing phosphor heads, chevrons, and decaying wakes.

## 32.2 Code Integration

### 1. Animated Path Tracer
```python
# Renders an animated glowing comet tracer along an arbitrary curve
self.draw_path_tracer(
    path=flight_corridor_path,
    progress=p,                 # [0.0 - 1.0]
    trail_length=180.0,         # Trailing wake length in pixels
    color="cyan",               # "cyan", "amber", or RGB tuple
    width=3.5,
    head_glow=True,
    head_marker=True,           # Directional chevron
    head_radius=6.0,
)
```

### 2. Follow Path Context Manager (`follow_path`)
Positions, rotates, and banks the canvas so any standard drawing call inside the block is automatically locked and aligned to the curve:

```python
with self.follow_path(flight_corridor_path, progress=p):
    # Origin (0, 0) is at the curve point, rotated along tangent and banked into turns!
    self.screen.draw_circle((0, 0), radius=10, color=(255, 255, 255))
    self.draw_photo_cutout(aircraft_sprite, pos=(-20, -15))
```

### 3. Procedural Spline Builders
```python
from engine.geometry import create_arc_path, create_catmull_rom_path

# Arced trajectory between two coordinates
arc_path = create_arc_path(p1=(200, 300), p2=(800, 400), arc_height=75.0)

# Smooth spline through waypoint list
spline_path = create_catmull_rom_path([(100, 200), (350, 450), (600, 150), (900, 300)])
```

---

# 33. Detective Board Evidence Webbing & Archival Tack Primitives (`engine.ui`)

The engine provides broadcast-grade visual journalism primitives for physical conspiracy and investigative evidence boards (Vox, Johnny Harris, Netflix documentaries):
- **Red Yarn Evidence String (`draw_evidence_string`)**: Physics-modeled catenary rope/string droop under gravity, animated progressive stretch sweep, multi-ply fiber twist texture, elevated paper drop shadow, and pushpin anchor loop knots with dangling tails.
- **Archival 3D Pushpin (`draw_pushpin`)**: Multi-layer thumb tack with paper puncture hole, base collar bevel, 3-stop spherical radial gradient acrylic dome, and crisp off-center specular glint dot.
- **Drafting / Masking Tape (`draw_masking_tape`)**: Translucent beige paper tape with dispenser-blade serrated/torn zigzag ends, thumb press micro-creases, and elevated paper drop shadow.

## 33.1 Mathematical Architecture

### 1. Catenary Gravitational Sag
Real yarn suspended between two points $P_1 = (x_1, y_1)$ and $P_2 = (x_2, y_2)$ droops downward in the $+y$ direction under gravity.
The engine approximates physical catenary suspension using an exact cubic Bézier formulation:
$$C_1 = P_1 + \frac{1}{3}(P_2 - P_1) + \vec{S}$$
$$C_2 = P_1 + \frac{2}{3}(P_2 - P_1) + \vec{S}$$
Where $\vec{S} = (0, \frac{4}{3} \cdot \text{slack})$.
At the curve midpoint $t = 0.5$, the displacement is exactly:
$$B(0.5) = \frac{P_1 + P_2}{2} + (0, \text{slack})$$
For near-vertical pins where $|x_2 - x_1| < 0.20 \cdot \text{dist}$, the sag seamlessly blends a perpendicular displacement so hanging cords bow outward naturally instead of collapsing into a flat overlap.

### 2. Multi-Tiered Yarn Fiber Synthesis
To achieve authentic spun tactile yarn rather than flat vector lines:
1. **Cast Paper Drop Shadow**: Offset $(dx=3, dy=5)$ with Gaussian blur $\sigma = 2.8\text{ px}$.
2. **Under-Stroke Shadow**: Dark crimson fiber base defining stroke thickness and depth.
3. **Primary Yarn Fiber**: Vibrant core color with round stroke caps.
4. **Twisted Ply Sheen**: Lightened dashed stroke (`DashPathEffect.Make([4.0, 3.5], 0.0)`) simulating twisted spun plies.
5. **Anchor Loop Knots**: Tied yarn loop around the pushpin with dangling cut tails at $P_1$ (and $P_2$ when progress $\ge 0.98$).

### 3. 3D Pushpin Lighting & Anatomy
A true physical pushpin consists of 5 optical layers:
1. **Paper Drop Shadow**: Soft oval blurred shadow offset $(dx=0.45r, dy=0.70r)$.
2. **Needle Puncture Hole**: Dark puncture dot (`#0F172A`) at the exact pin contact point.
3. **Flange / Collar**: Darker base plastic ring touching the paper.
4. **Spherical Acrylic Head**: Offset 3-stop radial gradient (`skia.GradientShader.MakeRadial`) from upper-left specular rim to deep lower-right ambient occlusion.
5. **Specular Glint Dot**: High-intensity white highlight dot at $(-0.32r, -0.36r)$.

### 4. Dispenser Serrated Tape Teeth
Real masking tape pulled from a tape dispenser has zigzag serrations at each cut end.
The engine procedurally constructs the tape polygon with teeth pitch $p \approx 3.5\text{ px}$ and tooth depth $d \approx 2.5\text{ px}$, alternating outward and inward along the cutting blade. It also includes subtle thumb-pressed diagonal micro-creases and translucent adhesion sheens.

## 33.2 Code Integration

### 1. Animated Evidence String (`draw_evidence_string`)
```python
# Pinned between two document anchors with catenary sag
self.draw_evidence_string(
    p1=(240, 180),
    p2=(780, 240),
    progress=p,                 # [0.0 - 1.0] animated stretch sweep
    slack=35.0,                 # Gravitational droop in pixels
    color="red",                # "red", "crimson", "yellow", "amber", "white", "black", "blue", or (r, g, b)
    width=2.8,
    shadow=True,
    knot=True,                  # Loop knots wrapping around pushpins
)
```

### 2. Archival 3D Pushpins (`draw_pushpin`)
```python
# Pinned into cork board or document photo
self.draw_pushpin(
    pos=(240, 180),
    color="ruby",               # "ruby", "brass", "silver", "emerald", "sapphire", "black", "amber", "white"
    radius=7.5,
    shadow=True,
)
```

### 3. Masking / Drafting Tape (`draw_masking_tape`)
```python
# Securing the corner of a document sheet
self.draw_masking_tape(
    rect=(320, 150, 100, 26),   # (x, y, width, height)
    angle_deg=-15.0,            # Rotation angle around center
    torn_edges=True,            # Serrated dispenser-cut teeth
    color="beige",              # "beige", "scotch", "yellow", "white"
    alpha=0.85,                 # Translucency letting document show through
    shadow=True,
    creases=True,               # Physical thumb-press micro-creases
)
```

### 4. Complete Detective Board Scene Example
```python
# Pinned photo with masking tape and pushpins
self.draw_document_sheet(rect=(120, 100, 320, 420), title="SUBJECT PROFILE")
self.draw_masking_tape(rect=(200, 85, 90, 24), angle_deg=-10.0)
self.draw_photo_cutout(photo_img, pos=(600, 250))
self.draw_pushpin(pos=(280, 100), color="ruby")
self.draw_pushpin(pos=(600, 210), color="ruby")

# Red yarn connecting the profile to the photo
self.draw_evidence_string(
    p1=(280, 100),
    p2=(600, 210),
    progress=1.0,
    slack=28.0,
    color="red",
)
```

---

# 34. Curved Typography on Paths (`draw_text_on_path`)

The engine provides broadcast-grade typography along arbitrary vector curves, Bézier splines, flight corridors, circular emblems, and river networks:
- **Path Polymorphism**: Directly accepts `skia.Path`, lists of waypoint coordinates `[(x1, y1), ...]`, circular arc builders (`create_circle_path`), or `PathFollower` instances.
- **Tangential Alignment & Flow**: Precision alignment (`"left"`, `"center"`, `"right"`) along the contour length measured via `skia.PathMeasure`.
- **Normal Baseline Offset (`v_offset`)**: Shifts text perpendicularly outward/inward from the path baseline without distortion.
- **Letter Spacing / Tracking**: Custom tracking (`letter_spacing`) for editorial cartography, badges, and seals.
- **Contour Inversion (`reverse=True`)**: Reverses contour direction for bottom arcs so text reads upright from left to right.
- **Animated Typewriter Reveal (`progress`)**: Smooth character-by-character typewriter reveal along the curve ($p \in [0.0, 1.0]$).
- **Multi-Pass Styling**: Drop shadows with Gaussian blur, outline strokes (`stroke_width`), and subpixel anti-aliasing.

## 34.1 Architecture & Mathematical Foundations

1. **Path-Normal Parameterization**:
   Skia's underlying path contour engine maps horizontal coordinate $x$ to distance $s$ along the curve, and vertical coordinate $y$ to distance $n$ along the curve's perpendicular normal vector $\vec{n}(s)$.
   Applying `matrix.setTranslate(h_offset, v_offset)` translates the text by $h\_offset$ along the tangent, and $v\_offset$ along the normal vector.
2. **Alignment & Measurement**:
   Total path contour length $L = \text{PathMeasure}(path).getLength()$.
   Total text width $W = \sum \text{measureText}(c_i) + (N - 1) \cdot \text{spacing}$.
   - `"left"` / `"start"`: $h\_offset = \text{offset}$
   - `"center"` / `"middle"`: $h\_offset = \frac{L - W}{2} + \text{offset}$
   - `"right"` / `"end"`: $h\_offset = L - W - \text{offset}$
3. **Contour Reversal (`reverseAddPath`)**:
   For circular seals, badges, or inverted bends, `reverseAddPath` reverses the contour vertices back-to-front, preserving upright orientation along bottom arcs.

## 34.2 Code Integration

### 1. In `GameScene` / `Surface`
```python
# Centered title along a quadratic Bézier flight corridor
self.draw_text_on_path(
    text="TACTICAL FLIGHT CORRIDOR // AIRSPACE ECHO",
    path=flight_corridor_path,
    align="center",
    font="Inter",
    size=22,
    bold=True,
    color=(56, 189, 248),
    shadow=True,
    shadow_offset=(2.0, 3.0),
    shadow_blur=2.5,
)
```

### 2. Circular Badges, Seals & Currency Rings
```python
from engine.geometry import create_circle_path

# Upper arc (left-to-right over top)
p_top = create_circle_path(center=(400, 300), radius=140, start_angle_deg=-180, sweep_angle_deg=180)
self.draw_text_on_path(
    text="DEPARTMENT OF RECONNAISSANCE",
    path=p_top,
    align="center",
    font="Inter",
    size=16,
    bold=True,
    letter_spacing=2.5,
)

# Lower arc (left-to-right across bottom, right-side up)
p_bot = create_circle_path(center=(400, 300), radius=140, start_angle_deg=180, sweep_angle_deg=-180)
self.draw_text_on_path(
    text="OFFICIAL ARCHIVAL RECORD",
    path=p_bot,
    align="center",
    font="Inter",
    size=15,
    bold=True,
    letter_spacing=2.0,
    v_offset=-4.0,              # Normal baseline adjustment
)
```

### 3. Animated Typewriter Reveal Along Spline Waypoints
```python
# Pass list of coordinate tuples directly
waypoints = [(100, 300), (350, 450), (600, 200), (850, 350)]

self.draw_text_on_path(
    text="CLASSIFIED PAYLOAD DETECTED",
    path=waypoints,             # Auto-converted to Catmull-Rom spline
    progress=self.smoothstep(0, 1, t),  # Animated typewriter reveal
    align="left",
    offset=30.0,
    font="Fira Code",
    size=20,
    color=(250, 204, 21),
    stroke_width=2.0,
    stroke_color=(15, 23, 42),
)
```

### 4. Direct via `PathFollower`
```python
follower = PathFollower(flight_path)
follower.draw_text(self.canvas, "CORRIDOR ALPHA", align="center", size=18)
```

---

# 35. Optical Film Grain & Gradient Debanding (`engine.shaders.grain`, `engine.shaders`)

The engine provides broadcast-grade 16-bit periodic Blue Noise synthesis, Triangular Probability Density Function (TPDF) gradient debanding, and physical silver-halide sensitometry response curves:
- **Periodic High-Pass Blue Noise**: Synthesized via 2D FFT with zero DC component, guaranteeing seamless spatial tiling without edge boundaries or repeating visual artifacts.
- **Physical Sensitometry Response Curve**: Grain naturalistically blooms in the midtones (peaking at 50% luminance) and rolls off to zero in deep shadows and specular highlights, matching Kodak Vision3 motion picture stock behavior.
- **16-bit TPDF Debanding**: Replaces noticeable 8-bit banding steps on subtle dark backgrounds, gradients, and soft radial vignettes with imperceptible high-frequency triangular dither.
- **Authentic Film Gate Cadence**: Deterministic frame-by-frame temporal jittering driven by physical shutter rates (24/30 fps) using low-discrepancy Weyl offsets.
- **Dual Pipeline Parity**: Identical visual output across ModernGL GLSL fragment shaders (GPU) and native Skia CPU raster fallbacks.

## 35.1 Mathematical Architecture

### 1. Periodic Blue Noise Fourier Synthesis
White noise $W(x, y)$ is transformed to the frequency domain via 2D Discrete Fourier Transform:
$$\hat{W}(u, v) = \mathcal{F}_{2D}\{W(x, y)\}$$
A continuous radial high-pass filter profile $H(r)$ is applied where radial frequency $r = \sqrt{u^2 + v^2}$:
$$H(r) = \text{clamp}\left(\frac{r - 0.05}{0.15}, 0.0, 1.0\right), \quad H(0, 0) = 0.0$$
The zero DC frequency condition ($H(0, 0) = 0$) guarantees zero mean ($\mu = 0$), ensuring film grain never shifts the scene's exposure or color temperature. The inverse transform $\mathcal{F}_{2D}^{-1}$ yields a periodic spatial matrix $B(x, y) \in [-1.0, 1.0]$ with continuous boundary conditions:
$$B(0, y) \approx B(N-1, y), \quad B(x, 0) \approx B(x, N-1)$$

### 2. Physical Sensitometry & Midtone Weighting
In physical photographic emulsions, silver halide crystal clumps are optical absorbers visible primarily in midtones ($Lum \approx 0.5$). In dense shadows ($Lum \to 0$) and bleached highlights ($Lum \to 1$), individual grain crystals wash out.
In Skia, applying the Blue Noise texture with `skia.BlendMode.kOverlay` centered at neutral gray $128$ mathematically implements this parabolic response:
$$\Delta_{\text{overlay}}(Lum, \delta) = \begin{cases} 2 \cdot \delta \cdot Lum & Lum \le 0.5 \\ 2 \cdot \delta \cdot (1 - Lum) & Lum > 0.5 \end{cases}$$
In the ModernGL composite shader, 16-bit TPDF dither is weighted with a midtone response curve while retaining a subtle shadow floor for gradient debanding:
$$w_{\text{grain}}(Lum) = \text{mix}\left(0.40, 1.0, 4.0 \cdot Lum \cdot (1.0 - Lum)\right)$$

### 3. Emulsion Presets
The engine ships with calibrated film stock presets:
- `"deband_only"` ($0.004$): Ultra-fine 16-bit dither strictly to eliminate gradient banding bars.
- `"subtle"` ($0.010$): Pristine digital 4K finish with micro-texture.
- `"35mm"` ($0.020$): Authentic Hollywood 35mm motion picture negative (Kodak Vision3 500T).
- `"16mm"` ($0.038$): Grittier 16mm documentary / investigative journalism texture.
- `"archival"` ($0.058$): Vintage high-contrast 8mm/16mm historical archival film.

## 35.2 Code Integration

### 1. In `GameScene` (Automatic Per-Frame Rendering)
```python
class MyInvestigativeScene(GameScene):
    def setup(self):
        # Enable 35mm motion picture grain across all frames
        self.enable_film_grain(preset="35mm")

    def draw(self, frame: int):
        self.screen.clear((15, 23, 42))
        self.draw_document_sheet(...)
        # Film grain is automatically applied at the end of render_frame!
```

### 2. Manual Surface Application (`apply_film_grain`)
```python
# Apply directly to any Surface canvas
surface.apply_film_grain(
    preset="16mm",             # "deband_only", "subtle", "35mm", "16mm", "archival"
    time_sec=self.t,           # Physical shutter advance
    monochrome=True,           # True for B&W silver halide, False for color dye clouds
)
```

### 3. Gradient Debanding (`apply_gradient_debanding`)
```python
# Eliminates 8-bit color banding steps on dark backgrounds or vignettes
surface.apply_gradient_debanding(strength=1.5)
```

### 4. Custom Regional Grain (`draw_film_grain`)
```python
# Render grain over an archival photo cutout or specific card
self.draw_film_grain(
    rect=(100, 200, 400, 300),
    intensity=0.035,
    time_sec=self.t,
    shutter_fps=24.0,
)
```

---

# 36. Forensic Optical Magnifying Loupe (`draw_magnifying_loupe`, `engine.ui`)

The engine provides broadcast-grade forensic magnifying loupes and optical inspection callouts for visual journalism, declassified document analyses, satellite cartography, and micro-evidence inspection (Vox, NYT Visual Investigations, Frontline):
- **Subpixel Mitchell-Netravali Magnification**: Samples underlying canvas pixels or source images at `source_pos`, scaling by `zoom` into a circular lens disc of radius `radius`.
- **Physical Multi-Stop Metallic Bezels**: Calibrated metallic frame gradients (`"tactical"` matte gunmetal slate, `"brass"` archival gold, `"silver"` brushed aluminum, `"ruby"` anodized red) with 24-tooth perimeter grip knurling, inner retaining groove, and outer hairline highlights.
- **Optical Glass Anatomy**: Elevated soft drop shadow, ambient occlusion rim vignette, optical glass blue-cyan tint, and curved specular crescent glare reflections.
- **Forensic Reticle & Graticule**: Precision crosshairs with center aperture gap, millimeter/micron subdivision tick marks, concentric dashed targeting ring, and dynamic `"2.5X"` telemetry readouts.
- **External Tangent Callout Cones**: When positioned as an offset callout (`center != source_pos`), automatically computes external tangents to render a translucent callout cone beam, dashed guide lines, and target corner brackets framing the source inspection region.
- **Ergonomic Handle & Telemetry Badges**: Optional machined grip handle at custom angles and dark slate telemetry card plates (`label`, `subtitle`).

## 36.1 Mathematical Architecture

### 1. External Tangent Beam Geometry
When magnifying loupe center $C = (cx, cy)$ is offset from source target $S = (sx, sy)$ by distance $d = \|C - S\|$:
The target area on the source has radius $r_{\text{src}} = \frac{R}{\text{zoom}}$ where $R$ is the loupe radius.
The external tangent half-angle offset $\alpha_t$ is:
$$\alpha_t = \arcsin\left(\frac{R - r_{\text{src}}}{d}\right)$$
The tangent contact angles on the loupe and source circles are:
$$\theta_{\text{tan}} = \theta \pm \left(\frac{\pi}{2} - \alpha_t\right), \quad \theta = \text{atan2}(cy - sy, cx - sx)$$
This yields exact geometric tangency lines between the target indicator brackets and the outer lens circumference, forming a natural perspective callout cone.

### 2. Resolution-Invariant Scaling Contract
In `GameScene`, all logical 1080p parameters (`source_pos`, `center`, `radius`, `bezel_width`, `handle_length`) are automatically mapped via `self.scale`:
$$\vec{P}_{\text{physical}} = \vec{P}_{\text{logical}} \cdot \text{scale}$$
Guaranteeing exact subpixel alignment across 480p, 720p, 1080p, 2K, and 4K outputs.

## 36.2 Code Integration

### 1. Offset Inspection Callout with Guide Lines (`GameScene`)
```python
# Inspecting a signature or coordinate on an archival document
self.draw_magnifying_loupe(
    source_pos=(420, 310),            # Coordinate of the detail on the document
    center=(820, 260),                # Position of the magnified lens callout
    radius=95.0,                      # Loupe radius in logical pixels
    zoom=3.0,                         # 3.0x Mitchell magnification
    bezel_style="brass",              # "brass", "tactical", "silver", "ruby"
    reticle=True,                     # Forensic crosshairs & millimeter ticks
    reticle_color="amber",            # "amber", "cyan", "emerald", "white", "red"
    show_callout_cone=True,           # Translucent beam & tangent dashed guide lines
    label="SIGNATURE ANALYSIS",       # Telemetry header badge
    subtitle="EXHIBIT 04 // 3.0X",
    handle=True,                      # Ergonomic metallic handle
    handle_angle_deg=45.0,
)
```

### 2. In-Situ Magnifying Glass (Over Document Text)
```python
# Positioned directly over the text being magnified
self.draw_magnifying_loupe(
    source_pos=(600, 400),
    radius=80.0,
    zoom=2.5,
    bezel_style="tactical",
    reticle_color="cyan",
    show_callout_cone=False,
)
```

### 3. Explicit Source Image Magnification
```python
# Magnify a specific satellite map image rather than current canvas
self.draw_magnifying_loupe(
    source_pos=(1200, 850),
    center=(960, 540),
    radius=120.0,
    zoom=4.0,
    source=satellite_recon_image,
    bezel_style="silver",
    label="SATELLITE RECONNAISSANCE",
    subtitle="RESOLVED AT 0.35M GSD",
)
```

---

# 37. Optical Depth of Field (DoF) & Bokeh Blur (`engine.shaders.dof`, `engine.shaders.postprocessing`)

The engine provides broadcast-grade Optical Depth of Field (DoF) and creamy aperture Bokeh Blur across both ModernGL GPU post-processing shaders and Skia 2D CPU raster rendering:
- **Thin-Lens Geometrical Circle of Confusion ($CoC$)**: Exact physical calculations using focal length ($f$), f-stop ($N$), focal plane distance ($d$), and subject depth ($s$).
- **Stratified Multi-Tier Tilt-Shift Falloff**: Smooth Gaussian falloff gradients simulating miniature diorama lenses and tabletop desk perspective planes with configurable tilt angles (`angle_deg`).
- **16-Sample Vogel Spiral Bokeh Convolution**: GPU fragment shader generating circular, hexagonal (6-blade), and octagonal (8-blade) aperture iris geometries with specular highlight bloom weighting.
- **Specular Highlight Expansion**: Isolates high-luminance elements and expands them into luminous bokeh discs with additive blending (`kPlus`), preventing dull muddy defocusing.
- **Tabletop 2.5D Camera Coupling**: Automatically computes depth of field based on desk pitch angle and roll tilt for investigative journalism explainers.
- **Physical Sensor Rendering Order**: Executes DoF defocus passes **before** optical film grain dither, preserving razor-sharp film emulsion crystals across both sharp and blurred regions.

## 37.1 Mathematical Architecture

### 1. Thin-Lens Geometrical Circle of Confusion ($CoC$)
For a camera lens with focal length $f$, f-number $N$, focused at subject distance $d$:
The aperture entrance pupil diameter is $A = \frac{f}{N}$, and magnification at the focal plane is $m = \frac{f}{d - f}$.
For an object at distance $s$, the geometric diameter of the blur circle (Circle of Confusion) formed on the sensor plane is:
$$c = A \cdot \frac{|s - d|}{s} \cdot m$$
Converting sensor circle diameter (in mm) into viewport pixel units:
$$\text{CoC}_{\text{pixels}} = c \cdot \left(\frac{W_{\text{viewport}}}{\text{sensor\_width\_mm}}\right)$$
At $s = d$ (the focal plane), $\text{CoC} = 0.0\text{ px}$ (pin-sharp). As $|s - d|$ increases, $\text{CoC}$ grows proportionally to aperture opening $A$.

### 2. Vogel Spiral Aperture Geometry & Warping (GLSL)
In the ModernGL composite shader pass, 16 stratified samples are distributed across the disk using the golden-ratio Vogel spiral:
$$\theta_i = i \cdot 2.39996323, \quad r_i = \sqrt{\frac{i + 0.5}{16}}$$
For an aperture diaphragm with $B$ mechanical blades (e.g. $B = 6$ for classic hexagonal portrait bokeh):
$$r_i \gets r_i \cdot \frac{\cos\left(\frac{\pi}{B}\right)}{\cos\left(\text{mod}\left(\theta_i, \frac{2\pi}{B}\right) - \frac{\pi}{B}\right)}$$
This transforms circular sampling discs into crisp polygonal aperture discs.

### 3. Specular Highlight Bloom Weighting
Defocusing light sources in real lenses concentrates high optical energy into specular highlights. The shader weights each sample by its luminance $L = 0.2126R + 0.7152G + 0.0722B$:
$$w_i = 1.0 + \left(\max(0.0, L_i - 0.65)\right)^2 \cdot \text{bokeh\_boost} \cdot 3.5$$
Producing luminous bokeh discs on bright points while maintaining smooth creaminess on midtones.

---

## 37.2 Python API Reference & Presets

### 1. `DOFConfig` Presets (`engine.shaders.dof`)
```python
from engine.shaders.dof import DOFConfig

# Calibrated for Tabletop 2.5D investigative desk perspective
cfg_desk = DOFConfig.tabletop(pitch=16.0)

# Shallow portrait / macro lens with vivid hexagonal bokeh discs
cfg_portrait = DOFConfig.portrait()

# Miniature diorama tilt-shift lens with 25° angled focal band
cfg_tilt = DOFConfig.tilt_shift(angle_deg=25.0)
```

### 2. Scene-Level Automatic DoF (`GameScene`)
```python
class InvestigativeExplainerScene(GameScene):
    def setup(self):
        # Enable continuous depth of field across all rendered frames
        self.enable_depth_of_field(
            enabled=True,
            focus_y=0.55,           # Normalized vertical focus line (0.0=top, 1.0=bottom)
            focal_range=0.22,       # Pin-sharp in-focus zone height
            max_blur=16.0,          # Defocus blur radius (px) at extremities
            angle_deg=0.0,          # Tilt angle (0.0 = horizontal)
            bokeh_boost=1.4,        # Specular highlight blooming multiplier
            aperture_blades=6,      # 0=circular, 6=hexagonal, 8=octagonal
        )

    def draw(self, frame: int):
        self.screen.clear((18, 24, 38))
        # Draw background documents, foreground pins, etc.
        # DoF is automatically applied before film grain in render_frame()!
```

### 3. Immediate Frame Application Methods
```python
# Apply depth of field immediately to the current canvas
self.apply_depth_of_field(focus_y=0.50, focal_range=0.20, max_blur=14.0)

# Apply tilt-shift diorama miniature blur
self.apply_tilt_shift_dof(focus_y=0.45, focal_range=0.18, max_blur=18.0, angle_deg=20.0)

# Apply full-frame optical bokeh blur with specular disc blooming
self.apply_bokeh_blur(blur_radius=12.0, bokeh_boost=1.5, aperture_blades=6)
```

### 4. `TabletopCamera` Integration (`engine.camera.tabletop`)
```python
cam = TabletopCamera(width=1920, height=1080, pitch=18.0, roll=-2.5)
cam.enable_depth_of_field(enabled=True, focus_y=0.58, focal_range=0.24, max_blur=16.0)

# Inside render loop:
with cam.apply(self.screen.canvas):
    self.draw_investigative_desk()

cam.apply_depth_of_field(self.screen)
```

### 5. ModernGL Post-Processing Pipeline Integration
```python
from engine.shaders import PostProcessingConfig, CinematicPostProcessor

# ModernGL post-processing with integrated 16-sample Vogel spiral bokeh DoF
cfg = PostProcessingConfig.cinematic()
cfg.dof = True
cfg.dof_focus_depth = 0.55
cfg.dof_focal_range = 0.22
cfg.dof_max_blur = 16.0
cfg.dof_aperture_blades = 6
cfg.dof_bokeh_boost = 1.4

self.set_post_processing(enabled=True, config=cfg)
```

---

# 38. Dynamic Document Scanning & Heatmap Radar Sweeper (`engine.ui`)

The engine provides broadcast-grade dynamic document scanning, PPI polar radar scopes, and spatial density heatmaps designed for investigative journalism, declassified document analyses, cybersecurity investigations, and defense/cartographic telemetry (Vox, NYT Visual Investigations, Bellingcat):
- **Dynamic Document Scanner (`draw_document_scanner`)**:
  - **4-Tier Luminous Laser Beam**: Bloom $\rightarrow$ Aura $\rightarrow$ Core $\rightarrow$ Centerline optical vector glow synthesis.
  - **Phosphor Trail Afterglow**: Exponential decay gradient simulating sensor persistence behind the moving scan line.
  - **Dual-Layer Content Reveal**: Automatically un-redacts or decrypts a secondary surface (`revealed_surface`) in the scanned wake.
  - **End Calipers & Reticles**: Precision measurement ticks and end brackets at beam extremities.
  - **Wavefront Sparkle Scatter**: Animated micro-particles and chromatic fringing along the scanning wavefront.
  - **Anomaly Target Brackets**: Animated corner brackets `┌ ┐ └ ┘` and telemetry tags triggered when the scan line passes coordinates.
  - **Telemetry HUD Badges**: Scanning progress percentage, coordinate readout, and checksum hash.
- **Plan Position Indicator (PPI) Polar Radar Sweeper (`draw_radar_sweeper`)**:
  - **Phosphor Persistence Sweep Wedge**: Circular sector gradient trailing behind the rotating beam simulating CRT radar phosphor decay.
  - **Concentric Metric Range Rings**: Calibrated distance rings with kilometer telemetry readouts.
  - **360-Degree Azimuth Dial**: Compass graduations (5°, 10°, 30°) and cardinal markers (`N`, `E`, `S`, `W`).
  - **Radar Contact Blips**: Aircraft/vessel tracks that flash bright white-hot when swept, trigger expanding ping ripples, and exponentially fade with heading vectors and telemetry data blocks.
  - **Tactical Machined Bezel**: Gunmetal slate outer ring with knurled grip teeth and outer specular rim glare.
- **Spatial Heatmap & Density Sweeper (`draw_heatmap_sweeper`)**:
  - **Continuous Gaussian Splatting**: Vectorized 2D density field accumulation from sparse or dense coordinates.
  - **Scientific Thermal Colormaps**: Turbo, Inferno, Thermal, Viridis, Cyberpunk, and Plasma.
  - **Sweeping Activation Wavefront**: Latent points illuminate into radiant thermal emissions as the laser wavefront sweeps across the map.
  - **Elevation Isolines & Colorbar Legend**: Concentric contour boundary rings and calibrated gradient scale strip.

## 38.1 Mathematical Architecture

### 1. Polar Radar Phosphor Persistence Decay
For a radar sweep arm at angle $\theta_{\text{sweep}}$ and a contact target at bearing $\theta_{\text{target}}$:
The relative angular difference trailing behind the beam is:
$$\Delta\theta = (\theta_{\text{sweep}} - \theta_{\text{target}}) \pmod{360^{\circ}}$$
The normalized contact brightness $I(\Delta\theta)$ follows a physical two-stage decay:
$$I(\Delta\theta) = \begin{cases}
1.0 & 0^{\circ} \le \Delta\theta < 8^{\circ} \quad \text{(active beam hit / ping flash)} \\
\exp\left(-\frac{\Delta\theta}{20^{\circ}}\right) & 8^{\circ} \le \Delta\theta < \theta_{\text{arc}} \quad \text{(exponential phosphor decay)} \\
0.16 & \Delta\theta \ge \theta_{\text{arc}} \quad \text{(standby faint track)}
\end{cases}$$
When $\Delta\theta < 8^{\circ}$, an expanding ping ripple ring $r_{\text{ping}} = r_0 + \Delta\theta \cdot 3.0$ radiates from the contact.

### 2. Gaussian Spatial Density Field
For $N$ data points $(x_i, y_i)$ with weights $w_i$ and radii $r_i$ (where $\sigma_i = 0.45 \cdot r_i$):
$$D(x, y) = \sum_{i=1}^{N} w_i \cdot \exp\left(-\frac{(x - x_i)^2 + (y - y_i)^2}{2\sigma_i^2}\right)$$
The scalar field $D(x, y) \in [0, 1]$ is mapped through a 256-stop pre-cached RGBA lookup table into continuous thermal radiance. When swept by a wavefront at $x_{\text{wave}}$, latent points ahead of the beam are dimmed to $18\%$ preview opacity, blooming sharply at $|x - x_{\text{wave}}| < 14\text{ px}$.

### 3. Resolution-Invariant Scaling Contract
In `GameScene`, all logical 1080p dimensions (`rect`, `center`, `radius`, `trail_length`, `beam_width`, target brackets, and points) are automatically scaled via `self.scale`, guaranteeing identical subpixel alignment from 480p up to 4K UHD.

---

## 38.2 Python API Reference & Code Examples

### 1. Dynamic Document Scanning with Content Reveal & Anomaly Brackets
```python
class ForensicAuditScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((15, 23, 42))

        # 1. Base redacted document
        self.draw_document_sheet((400, 150, 1120, 780), title="CONFIDENTIAL FORENSIC AUDIT")

        # 2. Holographic laser scan bar sweeping vertically across the document
        self.draw_document_scanner(
            rect=(400, 150, 1120, 780),
            progress=self.clamp(self.t / 4.0),   # 4-second sweep across page
            direction="vertical",                # "vertical" or "horizontal"
            palette="cyan",                      # "cyan", "emerald", "amber", "crimson"
            trail_length=140.0,                  # Trailing phosphor afterglow
            beam_width=3.5,                      # Centerline laser thickness
            sparkles=True,                       # Micro-scatter laser sparkles
            show_hud=True,                       # Dynamic HUD percentage badge
            target_brackets=[
                {"pos": (620, 340), "size": 38.0, "label": "OFFSHORE ACCOUNT // FOUND"},
                {"pos": (980, 520), "size": 38.0, "label": "SHELL COMPANY // DETECTED"},
            ],
            revealed_surface=unredacted_doc_surf, # Unredacted layer revealed in wake!
        )
```

### 2. Plan Position Indicator (PPI) Polar Radar Sweeper
```python
class NavalReconScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((8, 14, 24))

        # PPI Radar with rotating sweep arm, phosphor wedge, and tracking blips
        self.draw_radar_sweeper(
            center=(960, 540),                  # Center of radar scope (logical px)
            radius=320.0,                       # Scope radius
            angle_deg=None,                     # None = auto-rotate based on rpm
            rpm=24.0,                           # 24 RPM rotation speed
            palette="emerald",                  # "emerald", "amber", "cyan", "crimson"
            sweep_arc_deg=65.0,                 # Phosphor persistence trail arc
            range_rings=4,                      # 4 concentric 25KM distance rings
            azimuth_ticks=True,                 # 360-degree compass dial
            bezel=True,                         # Machined tactical bezel
            targets=[
                {"pos": (1080, 480), "label": "CONTACT 01 // 420 KTS", "speed": 42.0, "heading": 60.0},
                {"range": 180.0, "bearing": 215.0, "label": "PATROL BOAT // 28 KTS", "heading": 135.0},
            ],
            grid_lines=True,                    # Crosshairs & 45° diagonals
            hud_telemetry=True,                 # Live heading, RPM, and active tracks
        )
```

### 3. Spatial Heatmap Density Sweeper
```python
class ThermalSurveillanceScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((12, 18, 30))

        # Continuous Gaussian density field with scientific thermal colormaps
        heat_points = [
            (500.0, 350.0, 1.0, 100.0),        # (x, y, weight, radius)
            (750.0, 480.0, 0.85, 120.0),
            (920.0, 320.0, 0.70, 90.0),
        ]

        self.draw_heatmap_sweeper(
            rect=(300, 180, 1320, 720),
            points=heat_points,
            colormap="turbo",                   # "turbo", "inferno", "thermal", "cyberpunk"
            scan_p=self.clamp(self.t / 3.0),    # Sweeping activation wavefront
            sweep_type="linear",                # "linear" or "radial"
            contour_lines=True,                 # Elevation isolines
            contour_levels=4,
            show_colorbar=True,                 # Calibrated vertical legend strip
        )
```

---

## 39. World Map & 3D Globe Cartography Suite (`engine.maps`)

Broadcast-grade vector cartography and geospatial animation subsystem designed for high-impact visual journalism (Vox Atlas style), geopolitical explainers, and supply chain telemetry.

### Architectural Highlights
- **177 Sovereign Nations**: Bundled Natural Earth vector geometries indexed by ISO-3166 alpha-3 codes; zero heavy GIS dependencies (`geopandas`, `GDAL`, `PROJ` eliminated). Loads in <5 ms.
- **3D Rotating Orthographic Globe**: Realistic spherical projection with radial ocean shading, backface culling ($\cos(c) \ge 0$), curved graticule parallels/meridians, and 4-tier atmospheric limb bloom.
- **True Great-Circle Geodesic SLERP**: Spherical linear interpolation calculates realistic flight corridors across the Arctic/polar curves with Haversine distance readouts and animated vehicle markers (`"airliner"`, `"ship"`, `"drone"`).
- **Thematic Choropleth Data Maps**: Binds country ISO metrics to continuous thermal colormaps (`"turbo"`, `"inferno"`, `"viridis"`, `"cyberpunk"`) with calibrated legend cards.
- **Editorial Pins & Hotspot Highlights**: 4-tier glowing geographic pins, leader lines, and elevated drop-shadow country polygons.

```python
class GeopoliticalIntelligenceScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((10, 15, 26))

        # 1. 3D Rotating Globe with Tactile Ocean & Atmospheric Glow
        self.draw_cartographic_globe(
            center=(960, 540),                  # Center of globe (logical px)
            radius=360.0,                       # Globe radius
            center_lat=25.0,                    # Camera center latitude
            center_lon=self.t * 12.0,           # Rotate 12 deg/sec around longitude
            style="dark_slate",                 # "dark_slate", "editorial", "satellite", "cyberpunk"
            atmosphere_glow=True,               # 4-tier atmospheric rim glow
            graticule=True,                     # 30-degree lat/lon grid
        )

        # 2. Elevated Geopolitical Country Highlight with Glow
        self.draw_country_highlight(
            country_code="UKR",                 # ISO-3166 alpha-3 or name ("Ukraine")
            center_lat=25.0,
            center_lon=self.t * 12.0,
            projection="orthographic",
            glow=True,                          # 4-tier luminous vector synthesis border
            shadow=True,                        # Elevated drop shadow
            fill_color=(254, 240, 138),
            border_color=(234, 179, 8),
        )

        # 3. Great-Circle Flight Path with SLERP Arc and Vehicle Marker
        self.draw_geo_route(
            start_lat_lon=(51.5, -0.1),         # London Heathrow (51.5°N, -0.1°W)
            end_lat_lon=(35.7, 139.7),          # Tokyo Haneda (35.7°N, 139.7°E)
            progress=self.clamp(self.t / 4.0),  # Animated transit progress (0.0 -> 1.0)
            center_lat=25.0,
            center_lon=self.t * 12.0,
            projection="orthographic",
            vehicle_icon="airliner",            # "airliner", "ship", "drone"
            show_waypoints=True,                # Start/end waypoint concentric rings
            show_distance=True,                 # Haversine distance telemetry card
            color=(14, 165, 233),
        )

        # 4. Anchored Editorial Billboard Callout Pin
        self.draw_geo_pin(
            lat_lon=(50.4, 30.5),               # Kyiv coordinates
            title="KYIV",
            subtitle="STRATEGIC LOGISTICS CORRIDOR",
            center_lat=25.0,
            center_lon=self.t * 12.0,
            projection="orthographic",
            pin_color=(234, 179, 8),
        )

        # 5. Thematic Choropleth Mode (when switching to 2D Planar view)
        # self.draw_choropleth(
        #     data={"USA": 100.0, "CHN": 85.0, "DEU": 62.0, "IND": 78.0},
        #     colormap="turbo",
        #     projection="mercator",
        #     show_legend=True,
        #     legend_title="INDEXED GDP DENSITY",
        # )
```

---

## 40. Biology & Medical Explainer Suite (`engine.biology`)

Broadcast-grade vector biological illustration and physiological telemetry animation suite designed for scientific explainer videos (Kurzgesagt, Osmosis, Scientific American style), medical education, and biomedical documentaries.

### Architectural Highlights
- **Cardiovascular Hemodynamics (`engine.biology.human_anatomy.systems.cardiovascular`)**:
  - Anatomical 4-chamber human heart: Left/Right Atria, Left/Right Ventricles, Aorta Arch with 3 branches, Superior/Inferior Vena Cava, Pulmonary Trunk.
  - Physiological Cardiac Cycle: Systolic ventricular contraction (volumetric cinching + apex elevation), atrial booster pump, and elastic diastolic recoil based on Wiggers diagram.
  - Directional Hemodynamics: Deoxygenated venous blood (`#1E88E5`) vs oxygenated arterial blood (`#E53935`) animated along piecewise Bézier streamline paths.
  - Real-time Synced ECG Monitor: Mathematical P-Q-R-S-T cardiac wave synthesis matching heart rate (BPM) with millimeter medical grid and moving sweep head.
- **Neurology & Neuroimaging (`engine.biology.human_anatomy.systems.neurology`)**:
  - Sagittal Brain Anatomy: Frontal, Parietal, Occipital, and Temporal lobes with Cerebellum and Brainstem.
  - Dynamic fMRI Activation Glow: 4-tier luminous vector bloom highlights metabolic activity per cortical lobe.
  - Multipolar Neuron Schematic: Soma, branching dendrites, nucleus, myelin sheaths, nodes of Ranvier, and saltatory action potential conduction.
  - Action Potential Curve: Electrophysiological membrane voltage curve ($-70\text{ mV}$ resting to $+40\text{ mV}$ peak) with threshold indicators and real-time tracer.
- **Skeletal & Biomechanical Kinematics (`engine.biology.human_anatomy.systems.skeletal`)**:
  - Skeletal Framework: Cranium with eye orbits/nasal cavity, cervical/thoracic/lumbar spine, clavicles, sternum, ribcage, pelvis, and articulated limbs.
  - Forward Joint Kinematics: Parametric angular articulation at shoulders, elbows, hips, and knees.
  - Range of Motion (ROM) Indicators: Arced degree callouts and biomechanical load vectors.
  - Finite Element Stress Heatmap: Overlays Von Mises mechanical stress or bone mineral density (BMD) using scientific colormaps (`"inferno"`, `"turbo"`).
- **Clinical Imaging Modes (`engine.biology.human_anatomy.modes`)**:
  - Digital X-Ray Viewer: High-contrast fluoroscopy light box, film suspension clips, patient exposure telemetry ($kVp$, $mAs$), radiologist measurement calipers ($mm$), and pathology anomaly brackets.
  - Multi-Parameter ICU Biometrics HUD: Live clinical vital signs monitor (Heart Rate BPM, $SpO_2$ %, Blood Pressure mmHg, Respiratory Rate rpm, Body Temp °C).

```python
class BiomedicalExplainerScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((12, 18, 30))

        # 1. Anatomical 4-Chamber Heart with Systolic Pumping & Hemodynamic Streamlines
        self.draw_anatomical_heart(
            center=(480, 420),                  # Center coordinates (logical px)
            scale=1.1,                          # Visual scale
            bpm=72.0,                           # Heart rate (controls cycle speed)
            style="medical",                    # "medical", "hologram", "cyberpunk", "clinical_slate"
            cutaway=True,                       # Expose internal ventricles & valve lumens
            flow_particles=True,                # Animated blue & red blood streamlines
            show_labels=True,                   # Editorial leader pin callouts
        )

        # 2. Synchronized Clinical ECG / EKG Strip
        self.draw_ecg_strip(
            rect=(100, 780, 760, 180),          # Bounding rect (x, y, w, h)
            bpm=72.0,                           # Synced 1:1 with heart pump
            lead="LEAD II",                     # Clinical lead label
            grid=True,                          # Millimeter medical grid
            telemetry=True,                     # Live HR, QTc, and ST telemetry
            sweep=True,                         # Oscilloscope sweep head
        )

        # 3. Sagittal Brain with Dynamic fMRI Cortical Lobe Activation
        self.draw_anatomical_brain(
            center=(1250, 360),
            scale=0.95,
            active_lobes={"frontal": 1.0, "temporal": 0.75}, # fMRI hemodynamic highlights
            style="scientific",                 # "scientific", "fmri_thermal", "hologram", "cyberpunk"
            show_labels=True,
            neural_pulses=True,                 # Synaptic sparks traversing cortex
        )

        # 4. Multi-Parameter ICU Patient Biometrics Monitor
        self.draw_biometrics_hud(
            rect=(1520, 80, 360, 680),
            bpm=72.0,
            spo2=99.0,
            blood_pressure=(120, 80),
            resp_rate=16.0,
            temperature_c=37.0,
            patient_id="PT-2048-A",
        )

        # 5. Multipolar Neuron Schematic with Traveling Action Potential
        # self.draw_neuron_schematic(center=(960, 540), length=600.0, action_potential=True)

        # 6. Articulated Skeletal Kinematics with Bone Stress Heatmap
        # self.draw_anatomical_skeleton(
        #     center=(960, 540),
        #     joint_angles={"shoulder_left": 30.0, "elbow_left": 45.0},
        #     stress_map={"femur": 0.85, "spine": 0.60},
        #     show_rom=True,
        # )

        # 7. Clinical X-Ray Radiography Viewer with Calipers
        # self.draw_xray_viewer(
        #     rect=(100, 100, 800, 880),
        #     calipers=((250, 350), (450, 350)),
        #     anomaly_bracket=(400, 500, 45.0, "FRACTURE"),
        # )
```

---

## 41. Clinical 3D Human Anatomy & Medical Scan Subsystem (`engine.biology.human_anatomy`, `engine.biology.human_anatomy.loader`)

Hospital-grade 3D medical anatomy visualization engine powered by ModernGL physical depth buffering (32-bit Z-Buffer), authentic patient CT/MRI segmentations, biological PBR materials with subcutaneous forward scatter (SSS), dual-layer serous fluid clearcoat, cavity ambient occlusion, order-independent transparency (OIT), and real-time clinical diagnostics.

### Architectural Highlights
- **100% Genuine Clinical CT/MRI Segmentations**:
  - Direct 3D polygon segmentations from real patient scans (BodyParts3D, University of Tokyo / DBCLS, CC BY 4.0 & NIH 3D CC0). Unrestricted commercial use.
  - Zero external dependencies: pure Python + vectorized NumPy fast mesh decimation (Rossignac & Borrel spatial clustering).
  - Bundled as compressed `.npz` files in `engine/biology/human_anatomy/assets/`:
    - `heart.npz`: **43,187 vertices, 92,192 triangles, 19 distinct anatomical structures**: Complete 4-chamber myocardium + Great Vessels (ascending aorta, aortic arch, descending aorta, pulmonary trunk, SVC, IVC) + **Full Coronary Arterial Tree** (LMCA, Left Anterior Descending [LAD], Circumflex [LCx], Right Coronary Artery [RCA], Acute Marginals, PDA) + **Cardiac Veins** (Great Cardiac Vein, Coronary Sinus) + **Internal Valves** (Tricuspid, Mitral, Semilunar) + Papillary muscles.
    - `brain.npz`: **44,936 vertices, 96,130 triangles, 14 distinct anatomical structures**: High-resolution convoluted cerebral cortex (gyri & sulci), cerebellar folia, brainstem (pons & medulla oblongata), **Complete Ventricular Cerebrospinal Fluid (CSF) System** (Lateral ventricles with frontal/temporal/occipital horns, 3rd ventricle, Sylvian aqueduct, 4th ventricle, Choroid plexus), and deep subcortical nuclei (bilateral Thalami & Hippocampi).
    - `skull.npz`: **52,200 vertices, 106,992 triangles, 23 distinct anatomical structures**: Complete Craniofacial vault (frontal, parietals, occipital, temporals, sphenoid, zygomatics, maxillae, nasals, mandible) + **Complete Articulated Cervical Vertebral Column** (C1 Atlas, C2 Axis with odontoid dens, C3-C7 cervical vertebrae, Hyoid bone, Thyroid cartilage).
    - `skeleton.npz`: **194,538 vertices, 402,484 triangles, 193 distinct osteological structures**: Continuous skeleton spanning from cranial vertex to feet, including complete articulated hands (16 carpals, 10 metacarpals, 28 phalanges for all 10 fingers) and feet (14 tarsals, 10 metatarsals, 28 phalanges for all 10 toes).
    - `full_body.npz`: **336,739 vertices, 696,710 triangles, 220 distinct anatomical structures**: Unified multi-system human atlas integrating the translucent osteological frame, articulated hands & feet, brain in neurocranium, heart & lungs in thorax, viscera in abdomen, and kidneys/bladder in retroperitoneum.
  - Instantaneous load time: loads and compiles into GPU buffers in $<4\text{ ms}$!
- **Biological Physically Based Rendering (PBR) Shaders**:
  - **Subcutaneous Tissue Forward Scatter (SSS)**: Biological wrap diffuse light transport simulating light diffusion through blood-rich vascularized muscle and neural parenchyma.
  - **Dual-Layer Wet Serous Fluid Clearcoat**: Second specular lobe simulating glistening pericardial fluid, cerebrospinal fluid (CSF), and hydrated periosteum sheen.
  - **Deep Cavity Ambient Occlusion (AO)**: Directional shadowing in deep fissures, ventricular cavities, sulci, and vascular junctions.
  - `GL3DMaterial.living_myocardium()`: Deep ruby crimson living cardiac muscle, wet surgical operating theater sheen (roughness $0.26$, specular $0.92$), and microfacet wrap diffuse ($0.38$).
  - `GL3DMaterial.cerebral_cortex()`: Soft warm rose-grey neural tissue, delicate parenchymal diffuse, cerebrospinal fluid (CSF) hydration rim sheen.
  - `GL3DMaterial.cortical_bone()`: Dense calcified mineral matrix ivory luster (roughness $0.44$, metallic $0.0$).
- **Multi-Part View Modes**:
  - `view_mode="solid"`: Photorealistic biological tissue with SSS and serous fluid sheen.
  - `view_mode="translucent"`: Semi-transparent organ wall (`alpha=0.38`) revealing internal coronaries, valves, ventricular cavities, and deep nuclei via dual-pass depth buffering.
  - `view_mode="angiography"`: High-contrast iodinated contrast agent arterial bloom, highlighting coronary blood supply and lumen patency.
- **Wiggers Biomechanical Cardiac Pulsation**:
  - Follows authentic human Wiggers cardiac cycle: rapid isovolumetric contraction, systolic ejection, ventricular relaxation, and late diastolic atrial kick.
  - Left-ventricular helical torsion: rotates myocardium around the long axis by $8.5^\circ$ scaled towards the apex, accurately replicating genuine human myofiber twist!
- **DICOM Physical Millimeter Calibration Graticule**:
  - Exact calibrated millimeter ruler reticle (`show_graticule=True`) rendering true clinical scale bars ($100\text{ mm}$ with $10\text{ mm}$ major ticks).
- **Multi-Planar Reconstruction (MPR) Slicing Planes**:
  - Axial, sagittal, and coronal cross-sectional slicing with offset sliders to expose internal chambers, ventricles, and cranial cavity.
  - Slicing plane boundary outlined with glowing surgical cutline.
- **Radiological 3D Orientation Compass**:
  - Rotates synchronously with the organ in 3D: displays Superior ($S$), Inferior ($I$), Anterior ($A$), Posterior ($P$), Left ($L$), Right ($R$) according to standard DICOM radiological conventions.
- **Projected 3D Diagnostic Leader Pins & Callouts**:
  - Automatically projects 3D anatomical landmarks onto 2D screen coordinates with target reticles, dogleg leader lines, and illuminated clinical badges.
- **Precision 3D Calipers**:
  - Computes exact 3D Euclidean distances in millimeters ($mm$) between landmark points with dimension lines and physical scale tags (`show_calipers=True`, `caliper_points=((p1), (p2))`).
- **Real-Time ICU Telemetry HUD**:
  - Integrated Lead II ECG strip ($P\text{-}Q\text{-}R\text{-}S\text{-}T$ wave sweep), Heart Rate ($BPM$), Arterial Blood Pressure ($ABP\text{ mmHg}$), and $SpO_2$ saturation monitor.

### API Usage Example

```python
from engine.scene import GameScene

class Clinical3DAnatomyScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((10, 16, 26))

        # 1. Clinical 3D Patient Heart with Living Myocardium PBR & Wiggers Pulsation
        yaw = frame * 1.2
        self.draw_3d_anatomical_heart(
            center=(480, 480),                  # Viewport center (logical px)
            size=360.0,                         # Visual scale
            yaw=yaw,                            # 3D orbit yaw
            pitch=-10.0,                        # 3D orbit pitch
            bpm=72.0,                           # Cardiac cycle pulse rate
            view_mode="angiography" if frame > 60 else "solid",  # "solid" | "translucent" | "angiography"
            show_compass=True,                  # Radiological DICOM orientation compass
            show_graticule=True,                # DICOM physical millimeter scale ruler
            show_callouts=True,                 # Projected diagnostic leader pins (LAD, RCA, Aorta)
            show_calipers=True,                 # 3D calipers in mm
            caliper_points=((-14.0, 78.0, 5.0), (12.0, 78.0, 5.0)),
            show_telemetry=True,                # Real-time ICU ECG / vitals HUD
            telemetry_rect=(100, 760, 780, 200),
        )

        # 2. Clinical 3D MRI Brain with Cerebral Cortex & Deep Ventricular CSF System
        self.draw_3d_anatomical_brain(
            center=(1100, 480),
            size=360.0,
            yaw=-yaw,
            pitch=15.0,
            view_mode="translucent",            # Reveals glowing lateral ventricles & hippocampus
            show_compass=True,
            show_graticule=True,
            show_callouts=True,
            show_calipers=True,
            caliper_points=((-22.0, 12.0, 5.0), (22.0, 12.0, 5.0)),
        )

        # 3. Clinical 3D Helical CT Craniofacial Skeleton & Cervical Spine (C1-C7)
        self.draw_3d_anatomical_skeleton(
            center=(1650, 480),
            size=360.0,
            yaw=45.0,
            pitch=-5.0,
            show_compass=True,
            show_graticule=True,
            show_callouts=True,
            show_calipers=True,
            caliper_points=((0.0, -84.0, 12.0), (0.0, -138.0, 20.0)),  # Measures C1-C7 column
        )
```

## 42. Complete Full Human Body Anatomy Atlas (`engine.biology.human_anatomy.full_body`)

Medical-grade multi-system full-body human anatomical atlas rendering the complete human organism inside a translucent "Glass Body" envelope where every system and internal organ is simultaneously visible in anatomical register.

### Architectural Highlights
- **Translucent Glass Body Envelope (Integumentary Silhouette)**:
  - Medically proportioned 8-head canon adult silhouette spanning from cranial vertex to soles of feet.
  - Translucent glass fill with Fresnel rim glow simulating the BioDigital / Visible Human patient shell.
- **Complete Multi-System Organ Assembly**:
  - **Skeletal (Osteology)**: Neurocranium, mandible, 33-vertebra spine (C1-C7, T1-T12, L1-L5, Sacrum, Coccyx), 12 rib pairs with costal cartilage, sternum, clavicles, scapulae, pelvic basin, humeri, radii, ulnae, femurs, patellae, tibiae, and fibulae.
  - **Nervous (Neurology)**: Brain inside cranium with gyri/sulci, spinal cord descending down vertebral canal, brachial & sciatic nerve plexuses, and traveling action potential sparks.
  - **Respiratory (Pulmonology)**: Trachea with cartilaginous rings, carina, bronchial trees, 2-lobed left lung with cardiac notch, 3-lobed right lung, and dynamic tidal respiration.
  - **Cardiovascular (Circulation)**: 4-chamber heart with Wiggers pulsation, aortic arch with 3 supra-aortic branches, carotids, descending thoracic/abdominal aorta, common iliacs, femorals, SVC/IVC, jugulars, and circulating blood flow particles.
  - **Digestive & Visceral (Gastroenterology)**: Esophagus, liver with right/left lobes, gallbladder, stomach with J-curve, spleen, pancreas, large intestine frame (cecum, ascending, transverse, descending, sigmoid colon, rectum), and small intestine loops.
  - **Renal & Urinary (Urology)**: Bilateral bean-shaped kidneys, retroperitoneal ureters, and urinary bladder.
- **Clinical Tooling**:
  - 10 clinical leader pins with illuminated badges.
  - Physical height calipers ($1780.0\text{ mm}$ adult standard).
  - DICOM physical millimeter calibration graticule.

### API Usage Example

```python
from engine.scene import GameScene

class FullHumanAnatomyScene(GameScene):
    def draw(self, frame: int):
        self.screen.clear((10, 16, 26))

        # Render complete human body anatomy with all systems visible
        self.draw_full_human_anatomy(
            center=(960, 540),                  # Center of canvas
            height=920.0,                       # Stature in logical pixels
            time_sec=frame / 30.0,              # Timeline for pulse and breath
            view_preset="all",                  # "all" | "skeletal" | "visceral" | "circulatory" | "nervous"
            show_envelope=True,                 # Translucent Glass Body shell
            show_skeleton=True,                 # Full osteology
            show_nervous=True,                  # Brain, cord, nerves
            show_respiratory=True,              # Trachea & lungs
            show_cardiovascular=True,           # Heart & circulation
            show_digestive=True,                # Viscera & intestines
            show_urinary=True,                  # Kidneys & bladder
            show_labels=True,                   # Clinical leader pins
            show_calipers=True,                 # 1780mm stature calipers
            show_graticule=True,                # DICOM scale graticule
        )
```

---

## 43. Specialized Hospital & Doctor Visualization Tools (`engine.biology.human_anatomy.tools`)

Dedicated surgical, diagnostic, and radiological visualization toolkit designed specifically for clinical consultations, surgeon planning, radiologist measurement, and patient education.

### Available Tools
1. **Multi-Planar Reconstruction (MPR) Slicing Engine (`mpr_slicer`)**:
   - `apply_mpr_clipping(verts, faces, mpr_slice)`: Precision cross-sectional mesh clipping across Axial ($Y$), Sagittal ($X$), and Coronal ($Z$) surgical cut planes.
   - `draw_mpr_slice_plane_indicator(surface, plane, offset_mm, center, size)`: Renders illuminated diagnostic badges displaying the active cutting plane, anatomical axis, and physical offset in millimeters.
2. **Precision 3D Euclidean Calipers (`calipers_3d`)**:
   - `draw_calipers_3d(surface, pt_a, pt_b, model_mat, view_mat, proj_mat, viewport_dim, center, label, color, alpha)`: Measures true Euclidean physical millimeters between any two 3D anatomical landmarks, rendering crosshair endpoints, dynamic dimension lines, and illuminated millimeter readout badges.
3. **DICOM Physical Calibration Graticule (`dicom_graticule`)**:
   - `draw_dicom_graticule(surface, origin, length_px, calibrated_mm, orientation, alpha)`: Hospital-standard calibration scale ruler featuring 10mm major ticks, sub-millimeter ticks, and physical millimeter calibration labels for digital radiography.
4. **Radiological 3D Patient Orientation Compass (`orientation_compass`)**:
   - `draw_orientation_compass(surface, origin, rot_matrix, size, alpha)`: Real-time 3D orientation indicator with dynamic projection of Superior ($S$), Inferior ($I$), Anterior ($A$), Posterior ($P$), Left ($L$), and Right ($R$) patient anatomical axes.
5. **Clinical Landmark Callouts & Leader Pins (`clinical_landmarks`)**:
   - `CLINICAL_LANDMARKS`: Standard database of verified anatomical structures across 8 physiological systems.
   - `draw_clinical_landmarks(surface, landmarks, model_mat, view_mat, proj_mat, viewport_dim, center, alpha)`: Projected beacon rings on 3D organs, elbowed leader pins, and 2-line illuminated badges.
6. **ICU Bedside Telemetry HUD (`icu_telemetry`)**:
   - `draw_icu_telemetry_hud(surface, rect, time_sec, bpm, alpha)`: Hospital-grade intensive care vital signs console with synchronized Lead II ECG sweep, digital Heart Rate (BPM), Arterial Blood Pressure (ABP), and $SpO_2$ plethysmograph.















