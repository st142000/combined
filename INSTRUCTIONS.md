# Custom Video & Animation Engine — Master Developer & Engine Instructions (`INSTRUCTIONS.md`)

This document is the authoritative operational manual, developer playbook, and AI instruction guide for the custom **Google Skia & ModernGL Video & Animation Engine**. It covers all operational workflows, CLI command flags, core architectural invariants, authoring recipes, Visual Director instructions, multi-scene production, and common troubleshooting patterns.

---

## Table of Contents
1. [Engine Architecture & Core Philosophy](#1-engine-architecture--core-philosophy)
2. [CLI Command Center Reference](#2-cli-command-center-reference)
3. [The 7 Non-Negotiable Core Invariants](#3-the-7-non-negotiable-core-invariants)
4. [Master Scaling Matrix (Resolution Contract)](#4-master-scaling-matrix-resolution-contract)
5. [Authoring Recipes (Landscape & Shorts)](#5-authoring-recipes-landscape--shorts)
6. [Visual Director (`--edit`) Manual](#6-visual-director---edit-manual)
7. [Multi-Scene Video Projects (`VideoProject`)](#7-multi-scene-video-projects-videoproject)
8. [Troubleshooting & Common Pitfalls](#8-troubleshooting--common-pitfalls)
9. [Automated Verification & Testing](#9-automated-verification--testing)
10. [Client Brand Color Architecture & Design Tokens](#10-client-brand-color-architecture--design-tokens)
11. [Studio Tool Selection, Clean Atmosphere & Shorts Visual Retention](#11-studio-tool-selection-clean-atmosphere--shorts-visual-retention)

---

## 1. Engine Architecture & Core Philosophy

### What this Engine IS:
* **Google Skia-Python Core**: Pure CPU 2D vector rasterization with subpixel antialiasing, crisp text rendering, and true multi-core linear scaling ($O(N)$ with CPU cores).
* **ModernGL Hardware Pipeline**: GPU microfacet Cook-Torrance PBR shading, 3D geometry meshes, cinematic bloom, studio lighting, and post-processing.
* **100% Commercially Permissive**: Strict BSD, MIT, and Apache 2.0 dependencies. No GPL or copyleft restrictions.
* **Stateless Frame Renderer**: Visuals are rendered strictly as a pure mathematical function of frame index $f$ (`draw(self, f)`).
* **Interactive Visual Director**: Built-in visual workspace (`--edit`) enabling drag-and-drop element repositioning, 8-handle resizing, 15° snap-rotation, parameter tuning, animated keyframes, and companion JSON persistence.

### What this Engine IS NOT:
* **No Foreign Frameworks**: Do not import foreign rendering engines. Use our custom classes (`GameScene`, `Circle2D`, `Formula`, `Axes`, etc.).
* **NOT Stateful Loops**: Frame rendering must never accumulate persistent state across loop ticks (e.g. `self.x += 1`). State must be derived directly from frame index `f`.

---

### 1.1 Studio Directory Architecture & Multi-Client Hierarchy
The engine follows a strict studio production separation: **Core Engine vs. Client Productions Hub**, organized across **5 Dedicated Deliverable Disciplines** (Videos, Presentations, Documents, Graphics, Lottie):

```
combined/
├── engine/                             # CORE ENGINE (100% Client-Agnostic, Batteries-Included)
│   ├── core/                           # Surface, Window, SkiaFont, Rect
│   ├── fonts/                          # Curated SIL OFL-1.1 Bundled Fonts
│   ├── scene/                          # 1. Video Production (GameScene, VideoProject, parallel runner)
│   ├── presentation/                   # 2. Slide Decks (SlideDeck -> .pptx, 16:9 .pdf)
│   ├── documents/                      # 3. Documents (PDFDocument -> Typst A4/Letter .pdf)
│   ├── graphics/                       # 4. Visual Studio (GraphicCanvas -> Thumbnails, Banners, OG)
│   ├── lottie/                         # 5. Vector Lottie (LottieProject -> Pure vector .json, .lottie)
│   ├── editor/                         # Visual Director, Scrubber, Gizmo, Inspector
│   ├── geometry/                       # 2D & 3D procedural vector geometry
│   ├── graphs/                         # Calculus, Axes, charts, networks
│   ├── ui/                             # Glassmorphism, dialogue HUD, popups
│   ├── characters/                     # Rigged 2D puppet system
│   ├── assets/                         # Procedural vector components
│   ├── shaders/                        # ModernGL PBR shaders & Bloom
│   └── typesetting/                    # LaTeX / Typst math compiler
│
├── clients/                            # CLIENT & PRODUCTION WORKSPACES
│   │
│   ├── _template/                      # Starter Template (Clone for any new client)
│   │   ├── _brand/                     # Client brand kit (palette.py, characters.py, backgrounds.py, audio_profile.json, logos/)
│   │   ├── videos/<video_slug>/        # 1. Self-contained 16:9 videos (audio/, planning/, cues/, assets/, scenes/, project.py, renders/)
│   │   ├── shorts/<short_slug>/        # 2. Self-contained 9:16 Shorts (audio/, planning/, cues/, short_1.py, renders/)
│   │   ├── pictures/<picture_slug>/    # 3. Thumbnails, banners & infographics (renders/)
│   │   ├── presentations/              # 4. 16:9 Pitch decks (create_deck.py)
│   │   ├── documents/                  # 5. Technical whitepapers & reports (create_report.py)
│   │   └── lottie/                     # 6. Pure vector micro-animations (create_micro_animation.py)
│   │
│   ├── gridnum/                        # In-House Channel Productions (same `_template` layout)
│   │   ├── _brand/                     # Gridnum channel palette, logo, banner, watermark
│   │   ├── documents/                  # Scripts, research derivations, strategist notes
│   │   ├── videos/<video_slug>/        # Long-form YouTube series (16:9)
│   │   ├── shorts/<short_slug>/        # Mobile YouTube Shorts (9:16)
│   │   ├── pictures/<picture_slug>/    # Video thumbnails, posters, 4K wallpapers
│   │   ├── presentations/              # Pitch & lecture decks
│   │   └── lottie/                     # Pure vector micro-animations
│   │
│   └── [client_name]/                  # Isolated commercial client workspaces (exact `_template` layout)
│       └── ...
│
├── scripts/                            # Build utilities & tools
├── test.py                             # Verification test suite (15 tests)
├── API_REFERENCE.md
├── INSTRUCTIONS.md
└── SCENE_SPEC.md
```

* **Client Isolation Rule**: Core `engine/` never holds client assets, logos, or voiceovers. All client work lives in its own sandbox under `clients/<client_name>/`.
* **Gridnum Rule**: In-house channel productions are treated under the exact same client contract (`clients/gridnum/`).
* **Universal Resolution**: `pyproject.toml` enables `from engine import GameScene` from any subdirectory. Skeletons also include dynamic root discovery so scene files run out of the box regardless of folder depth.

---

## 2. CLI Command Center Reference

Every scene subclassing `GameScene` inherits a universal, zero-boilerplate command-line interface. Run scripts directly with standard flags:

### 2.1 Execution Modes

| Command | Flag | Description | Default Resolution |
| :--- | :--- | :--- | :--- |
| **Interactive Scrubber** | `--preview` / `-p` | Real-time scrubber playback window with milestone navigation and frame stepping. | **HD 720p** ($1280 \times 720$) |
| **Live Hot-Reload Preview** | `-p --watch` / `-p -W` | Launches preview player with live file watching. Code edits on disk instantly hot-reload the scene while preserving playback frame position! | **HD 720p** ($1280 \times 720$) |
| **Preflight Profiler** | `--profile-sample [N]` / `--preflight` | Renders $N$ evenly spaced frames (default `24`) offscreen without video encoding and reports `mean`/`p50`/`p95`/`max` latency + quadratic slowdown warnings. | Scene Default |
| **Fast Draft Proxy** | `--draft` / `--proxy` | Fast timing pass (`720p`, `30fps`, `ultrafast`, `supersample=1.0`) with sticky bypasses disabling post-processing, DoF, and motion blur even if `setup()` enables them. | **HD 720p @ 30fps** |
| **Master 4K Export** | `--master` | Final broadcast pass (`4K`, `60fps`, `preset=medium`, cinematic post-processing enabled unless `--no-post`). | **4K 2160p @ 60fps** |
| **Visual Director** | `--edit` / `-e` | Interactive visual layout editor: drag-and-drop, interactive rotation, keyframing, property sliders, and layout save. | Fits Monitor |
| **Production Render** | `--render` / `-r` | Multi-core parallel video render piped directly to FFmpeg. | **FHD 1080p** ($1920 \times 1080$) |
| **Still Photo Export** | `--still [F]` / `--photo` | Exports a crystal-clear single frame image (PNG) at frame `F` (defaults to frame 0). | Native Scene Size |
| **Animated GIF** | `--gif [file]` | Exports optimized Animated GIF with adaptive median-cut palette quantization. | Native Scene Size |
| **Web Player Bundle** | `--web [file]` / `--html` | Exports standalone interactive HTML5 frame scrubber bundle. | **HD 720p** |
| **Transparent Overlay** | `--alpha` / `--transparent` | Exports transparent video using Apple ProRes 4444 (10-bit alpha, auto-named `.mov`, or `--webm --alpha` for `.webm`). | FHD 1080p |
| **Automated Test Suite** | `--test` / `-t` | Runs the scene's automated mathematical and physics invariant verification suite. | Headless |

### 2.2 Resolution Presets

Override the default resolution by appending resolution flags to any command:

```bash
# Preview at fast draft 480p (2.25x faster CPU preview):
python my_scene.py --preview --sd

# Preview at standard 720p:
python my_scene.py --preview --hd

# Render production video at Full HD 1080p:
python my_scene.py --render --fhd

# Render high-resolution master video at 1440p (2K):
python my_scene.py --render --2k

# Export ultra-high-definition 4K still frame at frame 120:
python my_scene.py --still 120 --4k
```

### 2.3 Performance & Hardware Flags

| Flag | Argument | Description |
| :--- | :--- | :--- |
| `--watch` / `-W` | None | Enables live hot-reload watcher mode in interactive preview player (`-p`). Pressing `F5` / `Ctrl+R` also manually hot-reloads. |
| `-w` / `--workers` | `auto` or integer $N$ | Multi-core chunk render workers. `-w auto` utilizes all available CPU cores. |
| `--post` / `--bloom` | None | Enables ModernGL cinematic post-processing (Bloom, Tone Mapping, Vignette). Use `--no-post` to disable. |
| `--fps` | Integer (e.g. `30`, `60`) | Overrides scene frame rate (`--draft` defaults to `30`, `--master` defaults to `60`). |
| `--benchmark` / `--profile` | None | Prints per-frame render summary (`mean`, `p50`, `p95`, `max`, top slow frames, quadratic slowdown warning). |
| `-o` / `--output` | `<filepath>` | Overrides default output filename/path. |
| `--clean-cache` | None | Purges cached LaTeX and Typst SVG files (`engine/typesetting/.svg_cache`). |

> [!TIP]
> **8-Phase Studio Production Workflow**: When producing client videos or 9:16 Shorts, follow Phases 0–7 in [`.agents/skills/videos/`](file:///.agents/skills/videos/) (`00_voice_generation` -> `01_narration_ingest` -> `02_brand_ingest` -> `03_beat_planner` -> `04_visual_assembler` -> `05_sfx_director` -> `06_music_director` -> `07_qa_reviewer`) and [`.agents/rules/deliverables/video.md`](file:///.agents/rules/deliverables/video.md).

---

## 3. The 7 Non-Negotiable Core Invariants

Always adhere to these seven architectural rules when writing or modifying engine code:

### Rule 1: The Strict Scaling Contract (No Double Scaling)
* `self.get_font()`, `self.layout.rect()`, and high-level drawing primitives **already scale internally**.
* **NEVER** pass `int(size * sc)` to `self.get_font()`. Pass unscaled 1080p logical font sizes.
* **NEVER** multiply `self.layout.rect()` coordinates by `sc`. Its outputs are already converted to screen pixels.
* Consult the [Master Scaling Matrix](#4-master-scaling-matrix-resolution-contract) for every visual object.

### Rule 2: Clean Narration on Drafts & Mandatory Side-by-Side A/V Sync (Visuals-First, Then SFX, Then Music)
* **Always attach Phase 1 clean narration to `--draft` and Phase 4 renders** whenever `<project_dir>/audio/narration_clean.wav` exists (`if os.path.exists(AUDIO_CLEAN_PATH): self.add_sound(AUDIO_CLEAN_PATH, start_frame=0, trim_silence=False)`), so lip-sync, beat timing, and cut reviews play with full speech audio from Phase 1.
* **Mandatory Side-by-Side Audio+Video Sync Audit:** Before presenting any Phase 4 `--draft` (or promoting to `--fhd`/`--master`) when narration audio is present, audit the rendered `.mp4` side-by-side via multimodal Gemini (`gemini-3.8-flash` `video/mp4`)—cross-checking any suspect `narration_timeline.json` timings against real `.wav` `faster_whisper` word timestamps—to ensure zero early reveals, zero premature fade-outs, crisp silence-tail holds, and locked lip-sync.
* **Separated Audio Passes (SFX First -> Music Second):** Defer sound effects to Phase 5 (`05_sfx_director` -> `sfx_preview.mp4`) so SFX timing and levels are finalized cleanly against dialogue before adding background music in Phase 6 (`06_music_director`). When no Phase 1 narration exists, leave purely visual drafts silent by default.

### Rule 3: Pure Stateless Frame Rendering
* `draw(self, frame: int)` must be a pure, stateless function of `frame`.
* Never mutate instance variables across frames (e.g., `self.x += 1` inside `draw()`).
* Multiprocessing chunk workers render frames out of sequence in parallel. Any mutable state accumulator causes corrupted renders and flickering video artifacts.

### Rule 4: Real Engine Modules Over Hand-Rolled Primitives
* Always use our native engine modules first (`LineGraph`, `RiemannArea`, `Histogram`, `BarChart`, `PieChart`, `Table`, `Axes`, `VectorField`, `NetworkTree`, `Tangent`/`Secant`/`ProjectionLines`/`IntersectionMarker`, `Formula` + `.write()`/`.render_glow()`/`.get_bounds_of_color()`, `Circle2D`/`RightTriangle2D`/`Arrow`/`AngleArc`, `Camera3D` + `Sphere3D`/`Torus3D`/`Cuboid3D`/`ParametricSurface3D`, `PhysicsParticleField`/`RigidBody`/`Spring`, `NeuralNetworkBackground`, `UIRenderer(self, use_gl=True)`, `draw_studio_glow`, and `engine.biology`/`engine.maps`) as demonstrated in `clients/gridnum/videos/all_of_maths/`.
* **NEVER fake charts, curves, math, or complex diagrams** using raw loops of `draw_line_logical`, static `draw_progress_bar` rectangles, plain `draw_text` math strings, or walls of stacked `draw_card` boxes. Only drop to low-level Skia paths when authoring bespoke procedural geometry (e.g. harmonic shape morphs) styled with the 4-tier luminous stroke contract.

### Rule 5: Mandatory Workspace Hygiene & Cleanup
* Any temporary evaluation files, scratch scripts (in `scratch/`), frame dumps (in `scratch_frames/`), or test video renders created during design and verification must be deleted once implementation is finalized and verified.

### Rule 6: Clean Frame Rule (No Unrequested Labels, Captions, Timestamps, or Sound Animations)
* Unless the user **specifically asks** to include them, **NEVER** add any of the following chrome or overlay elements to Shorts or videos:
  1. **Client Labels / Brand Badges / Telemetry Pills** (e.g., `draw_pill`, `draw_badge` chrome/mode/time tags).
  2. **Captions / Subtitle Overlays** (e.g., rolling word boxes, synced phrase captions, `KineticTypography` subtitle overlays).
  3. **Video Timestamp Lines / Playback Progress Bars** (e.g., bottom timeline `draw_progress_bar` tied to scene playback progress).
  4. **Sound Animations / Visualizers** (e.g., `draw_audio_waveform`, `draw_activity_indicator`, spectrum bars, speaking pulse rings).

### Rule 7: 3D + 2.5D Character Standard & Camera Eye Contact
* Always use the connected **3D torso/arms + 2.5D pipeline (`use_gl=True`, `enable_3d_body=True`, `enable_25d=True`)** on every `PuppetCharacter` across videos and Shorts (never override `use_gl=False`, `enable_3d_body=False`, or `enable_25d=False`; `QAGate` rejects disabled 3D/2.5D character flags while the internal 2D helpers remain solely for atlas generation, FK bones, and headless GL fallback).
* Unless characters are explicitly staged in multi-character dialogue talking to each other (via `look_at(...)` or `eye_contact_camera=False`), every talking or anchoring character **MUST look directly into the camera toward the viewer** while general non-talking yaw poses naturally look in the direction the head is turned.
* Keep `CharacterConfig.eye_contact_camera=True` (default): Vestibulo-Ocular Reflex (VOR) automatically counter-rotates pupils onto the camera lens across `head_yaw` and `yaw_sway` **whenever the character is in talking/anchoring mode** (`speak_at`, `talk_at`, `apply_speech_sample`, `set_talk_state`, or `apply_mocap_at` with `lip_sync_track`/`eye_contact=True`), while non-talking yawing keeps pupils centered in the turned eye sockets.
* **Narration-Meaning Expression Morphing**: Never hold a talking character on one static expression across shifting spoken beats. Drive emotional transitions dynamically from the transcript/timeline meaning via `char.set_continuous_expression(weights, smile_bias=..., lock_thinking_arm=True)` smoothly crossfaded over `0.45s–1.2s` at phrase boundaries (combining `HAPPY`/`NEUTRAL` warmth, `THINKING`/`SURPRISED` curiosity on questions with `lock_thinking_arm=True` to keep camera eye contact, `SAD`/`NEUTRAL` for problems, and `HAPPY` reveals) instead of hard `set_expression()` snaps or off-camera look-aways.

### Rule 8: Natural Blended Speech Gestures
* Drive talking presenter arms through `SpeechSyncTrack` + `character.speak_at(t, track, gestures=True)` (rather than manual looping shoulder/elbow oscillations). The engine's `_build_gesture_choreography()` keeps arms gracefully downward-poised while mixing relaxed sides (`Family 0`), soft outward open gestures (`Family 1`), gentle hip-level poise (`Family 2`), and asymmetric emphasis (`Family 3`) calibrated to each narration's vocal percentiles, punctuation (`?`, `!`), and clause pauses.

### Rule 9: Gridless Graphs Unless Requested & Top-Studio Narration-Paced Animations
* **No Unrequested Graph Grid Lines (All Deliverables)**: Keep Cartesian grid lines `False` by default (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`, never enabling `show_y_grid=True` or polar grids unless specifically asked) across videos, Shorts, documents, carousels, presentations, and graphics.
* **Always Animate Available Graphs, Shapes & UI Elements (Videos & Shorts)**: In any video or 9:16 Short, always animate every graph (`progress`, `axes_progress`, `graph_progress`, `curve_progress`, `axes_duration`, `graph_duration`, tracer markers), shape (`Circle2D`, `Arrow`, `AngleArc`, 3D meshes, `render_sdf_card`), `Formula` (`.write()` / highlight bounds), and `UIRenderer`/UI element whenever animation parameters exist—never leave supported elements static. For **all** graphs (`LineGraph`, `BarChart`, `Histogram`, `ScatterPlot`, `PolarGraph`, `RiemannArea`, `Locus`), strictly stage **`axes lines -> ticks & labels -> plotted data (curves / bars growing smoothly from zero height / bins / points) -> tangent/overlays`**. Pace durations realistically to the narration (`NarrationTimeline.find_phrase_span()` / `schedule_on_phrase()`): keep UI, card, and `.write()` text reveals crisp (`0.35s–0.85s`) and diagram/curve draws smooth and studio-proportioned (`0.6s–1.8s` or natural clause-length progression, never unrealistically slow trickles or abrupt pops), paired with motivated camera choreography and `enable_micro_motion()` so the final render feels produced by a top animation studio.

### Rule 10: High-Budget Studio Director Blocking & Talking Presenter Fallback
* **Genuine Visuals First, Zero Weak Filler**: Whenever a narration beat supports a genuine, high-craft visualization (`LineGraph`, `Camera3D`, `VectorField`, `RiemannArea`, CSG/physics simulation), stage it with bold `70–85%` stage presence. Whenever **any length or span (`>= 1.8–2.0s`) lacks genuine standalone visuals**—or covers hooks, rhetorical pivots, conceptual bridges, or concise takeaways—**NEVER** fill the screen with empty canvas, static bare text, or low-quality filler cards. Direct that span using one of three studio presenter blocking patterns:
  1. **Center Solo Anchor (`x = 960` / `full_character`)**: Talking character dead-center with subtle optical push-in (`1.00x–1.05x`), rim lighting, and meaning-synced expressions for pure storytelling or rhetorical hooks.
  2. **Center Presenter + Flanking Side Animations/Text (One or Both Sides)**: Talking character centered (`x = 960`) flanked cleanly on **both left & right sides** (or beside one shoulder) by compact animated glassmorphic cards, Typst symbols, mini-diagrams, or contrasting visual tokens (`scene_3.py` Beat 4A).
  3. **Left/Right Presenter + Side Animation/Visuals**: Talking character positioned on the **left or right side** (`x ~ 405` or `x ~ 1515` on 16:9; `split` on 9:16) while compact animated visuals, equations, or mini-diagrams play cleanly on the opposite open stage, gliding smoothly out to hand full center stage to major diagrams (`scene_3.py` Beat 1).
* Act as a high-budget studio director when deciding which blocking gives the strongest top-class visual rhythm, while avoiding `< 1.8s` choppy flash cuts.

---

## 4. Master Scaling Matrix (Resolution Contract)

The engine runs at variable preview resolutions (480p, 720p, 1080p, 1440p, 4K). To guarantee pixel-perfect output without squished fonts or collapsed borders, use this matrix:

```python
self.W, self.H = self.screen.get_size()
self.scale = self.W / 1920.0  # 1.0 at 1080p, 0.444 at 480p DEV, 1.333 at 1440p
sc = self.scale
```

| Element / Class | Needs `sc`? | Recommended Usage | Underlying Engine Behavior |
| :--- | :---: | :--- | :--- |
| **Fonts (`self.get_font`)** | ❌ **NEVER** | `self.get_font("Inter", 32)` | Auto-scales via `round(size * self.scale)` with LRU glyph cache. Pre-scaling causes double scaling ($size \times sc^2$). |
| **Cards & Panels** | 🌟 **AUTO** | `self.draw_card(rect=(x, y, w, h), border_radius=16)` | Auto-scales dimensions, corner fillets, and borders with minimum 1px guardrails. |
| **Telemetry Pills & Badges**| 🌟 **AUTO** | `self.draw_pill(text="AI", font=font, rect=rect)` | Auto-centers text and auto-scales padding and borders across resolutions. |
| **Logical Primitives** | 🌟 **AUTO** | `self.draw_line_logical(surf, col, p1, p2, width=2)`<br>`self.draw_circle_logical(surf, col, center, radius)` | Accepts unscaled 1080p coordinates; auto-scales stroke thickness with `max(1, ...)` guardrails. |
| **Scalar / Point Math** | 🛠️ **HELPER** | `val = self.s(48)`<br>`pt = self.sp(x, y)` | `self.s()` guarantees positive dimensions never collapse to 0px on SD (480p). |
| **Typesetting (`Formula`)** | ❌ **NEVER on size** | `Formula("E = mc^2", font_size=56)` | `font_size` sets Typst vector point scale in World Space. Camera projects to screen automatically. |
| **World MObjects (`Circle2D`)**| ❌ **NEVER** | `Circle2D(radius=80, x=0, y=0)` | Lives in World Space ($1920 \times 1080$). Projected and scaled by `self.camera`. |
| **Layout Rects (`self.layout.rect`)**| ❌ **NEVER on output** | `rect = self.layout.rect("box", default=(100, 200, 600, 400))` | Output `Rect` coordinates and sizes are **already converted to screen pixels**. |
| **Layout Pos (`self.layout.pos`)** | ❌ **NEVER on output** | `pos = self.layout.pos("hero", default=(960, 540))` | Output `(x, y)` tuple is already translated into screen pixels. |
| **Assets in Screen Space** | ✅ **YES** | `self.assets.draw_rocket(x, y, scale=2.0 * sc, camera=False)` | When `camera=False`, the asset bypasses camera projection and must receive `* sc`. |
| **Assets in World Space** | ❌ **NO** | `self.assets.draw_rocket(wx, wy, scale=2.0, camera=True)` | The camera projects and scales the asset automatically. |
| **Puppet Characters** | ❌ **NEVER on scale** | `PuppetCharacter(scale_factor=230)` | `scale_factor` sets logical height in World Space. Pre-multiplying breaks proportions. |
| **Backgrounds (`MathGrid`)** | ✅ **YES** | `MathGridBackground(width=self.W, height=self.H, scale=sc)` | Grid cell sizes and vignettes must match active pixel canvas size. |
| **UI Widgets (`UIRenderer`)** | 🌟 **AUTO** | `self.ui.draw_definition_box(text)` | Auto-inherits scale from `self.scene.scale` by default. |

---

## 5. Authoring Recipes (Landscape & Shorts)

### 5.1 Landscape (16:9 — 1920×1080) Canonical Skeleton

Use for YouTube long-form, course lectures, technical explainers, and presentations:

```python
"""
videos/my_project/scene_1.py
Description: Introductory technical explainer scene
"""

import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from engine import GameScene, render_scene, Rect
from engine.constants import LOGICAL_W, LOGICAL_H
from engine.environment import MathGridBackground
from engine.ui import UIRenderer
from engine.typesetting import Formula

class IntroScene(GameScene):
    def setup(self):
        sc = self.scale
        self.bg = MathGridBackground(width=self.W, height=self.H, scale=sc)
        self.ui = UIRenderer(self)

        self.font_title = self.get_font("Inter", 44, bold=True)
        self.font_body  = self.get_font("Inter", 24)

        # LaTeX Formula in World Space
        self.formula = Formula(r"\nabla \times \mathbf{E} = -\frac{\partial \mathbf{B}}{\partial t}", font_size=52)
        self.formula.y = 80.0

    def draw(self, f: int):
        sc = self.scale
        self.bg.draw(self.screen)

        # 1. Timeline Progress Easing (Phase 1: Frames 0 -> 45)
        intro_t = self.tp(f, 0, 45)
        intro_alpha = self.ease_out3(intro_t)

        # 2. Headline with Layout Anchor (Configurable in --edit mode)
        title_pos = self.layout.logical_pos("title_pos", default=(960, 120))
        self.draw_text(
            "MAXWELL'S EQUATIONS",
            pos=title_pos,
            font="Inter",
            size=44,
            color=(0, 229, 255),
            anchor="center",
            alpha=intro_alpha,
            bold=True
        )

        # 3. Formula Rendering with Glow
        if f > 30:
            form_t = self.tp(f, 30, 75)
            self.formula.render_glow(self.screen, self.camera, alpha=self.ease_out3(form_t))

        # 4. Glassmorphism Info Card (Phase 2: Frames 60 -> 180)
        if f > 60:
            card_rect = self.layout.rect("info_card", default=(360, 480, 1200, 320))
            self.draw_card(rect=card_rect, bg_color=(16, 22, 36), border_color=(45, 60, 90), border_radius=12)

if __name__ == "__main__":
    IntroScene.run()
```

### 5.2 Mobile Shorts (9:16 — 1080×1920) Canonical Skeleton

Use for YouTube Shorts, Instagram Reels, and TikTok vertical explainers (`ShortsStageComposer` + real `LineGraph` / `Formula` / `PhysicsParticleField` / `MathGridBackground(..., vignette=False, spotlight=False)`):

```python
"""
clients/<client>/shorts/my_short/short_1.py
Description: Vertical 9:16 mobile Short with real engine graphs, Typst Formula, and clean atmosphere.
"""

import os
import sys

_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import GameScene
from engine.characters import PuppetCharacter, resolve_character_config
from engine.environment import MathGridBackground, resolve_background
from engine.graphs import LineGraph
from engine.physics.particles import PhysicsParticleField
from engine.scene import SHORTS_SAFE_RECT, ShortsStageComposer
from engine.typesetting import Formula
from engine.ui import UIRenderer


class ShortsScene(GameScene):
    LOGICAL_W = 1080
    LOGICAL_H = 1920

    def __init__(self, **kwargs):
        kwargs.setdefault("width", self.LOGICAL_W)
        kwargs.setdefault("height", self.LOGICAL_H)
        super().__init__(**kwargs)

    def setup(self):
        self.ui = UIRenderer(self, use_gl=True)
        # Clean backdrop matching all_of_maths: NEVER smudge with dark radial vignettes
        self.top_bg = MathGridBackground(
            width=self.render_w, height=self.render_h,
            bg_color=(8, 12, 22), line_color=(36, 52, 82),
            cell_size=64, minor_opacity=0.10, major_opacity=0.22,
            scale=self.scale, vignette=False, spotlight=False,
        )
        self.room_bg = resolve_background("flavia", width=self.render_w, height=self.render_h, scale=self.scale)
        self.dust = PhysicsParticleField(x=0.0, y=0.0, width=float(self.W), height=float(self.H), count=36, seed=7)
        # Center visually inside available assigned stage (`x=540`, safe max-width <= 800px clears x > 940 rail)
        self.graph = LineGraph(
            x=0, y=-330, width=740, height=480,
            series=[{"func": lambda x: x ** 2, "color": (56, 189, 248), "fill": True, "fill_alpha": 45}],
            x_min=-3, x_max=3, y_min=0, y_max=9,
            show_formula=True, formula_size=34,
        )
        self.title = Formula(r"\textbf{Exponential Divergence}", font_size=46, color=(255, 255, 255))
        self.character = PuppetCharacter(scale_factor=620, config=resolve_character_config("flavia"))
        self.stage = ShortsStageComposer(default_mode="split", split_ratio=0.585)
        self.enable_micro_motion(preset="subtle", particle_field=self.dust)

    def draw(self, f: int):
        t = float(f) / float(self.fps)
        self.micro_motion(f)
        self.clear()
        self.character.animate_idle(t)

        def _top_bg(surf, st):
            self.top_bg.draw(surf, f)
            self.draw_studio_glow(center=(540.0, 520.0), radius=(420.0, 280.0), color=(56, 189, 248), intensity=0.45)

        def _top_content(surf, st):
            self.graph.progress = self.ease_out3(self.clamp(t / 1.4))
            self.graph.draw(surf, camera=self.camera)

        self.stage.render(
            self, t,
            draw_top_bg=_top_bg,
            draw_top_content=_top_content,
            draw_bottom_bg=lambda surf, st: self.room_bg.draw(surf, f, time_sec=t, y_top=st.split_y * self.scale),
            character=self.character,
            head_shadow_alpha=0.0,
        )


if __name__ == "__main__":
    ShortsScene.run()
```

---

## 6. Visual Director (`--edit`) Manual

Launch Visual Director on any scene using `python scene.py --edit` (or `-e`).

```
======================================================================
VISUAL DIRECTOR — INTERACTIVE LAYOUT MODE
======================================================================
Controls:
  • Space               : Play / Pause
  • Left / Right        : Step 1 frame (Shift: 1 second)
  • Alt + Arrows        : Precision nudge (Shift: 10 units)
  • Click & Drag        : Move / Resize element
  • Top Handle Drag     : Rotate element (Shift: 15° snap)
  • Right-Click Slider  : Reset property to default
  • K                   : Add keyframe at playhead (Alt/Shift+K: remove)
  • J / L               : Jump to previous / next keyframe
  • Tab / S             : Toggle Property Inspector
  • H                   : Toggle Coordinate HUD
  • Ctrl + Z            : Undo layout changes
  • Ctrl + Shift+Z / Y  : Redo layout changes
  • Ctrl + S            : Save layout to layout.json
  • Esc                 : Deselect -> Close Inspector -> Exit
  • Q                   : Exit director
======================================================================
```

### 6.1 The Selection Gizmo & Rotation Handle
* **Hit-Testing**: Click any on-screen element or asset to select it. Nested objects (probes, formulas, badges) inside large cards are prioritized by bounding area.
* **Shift + Click**: Cycles selection through overlapping stacked elements.
* **Translation**: Drag inside the selection box to move with magnetic snapping guidelines.
* **8 Resize Handles**: Corner and edge handles provide bidirectional resizing.
* **Interactive Rotation**:
  * Drag the circular top handle (connected via cyan stem) to rotate the object around its visual center.
  * If the element sits near the top edge of the screen, the handle automatically flips to the bottom to prevent clipping.
  * Hold **`Shift`** to snap rotation to 15° increments ($0^\circ, 15^\circ, 30^\circ, 45^\circ, \dots$).
  * The info pill dynamically displays the angle in degrees (`Rotation: +45.0°`).

### 6.2 Keyframe Animation System
* Press **`K`** or click `[◆ Keyframe]` in the Property Inspector to add a keyframe capturing the element's current position and custom properties at the current playhead frame.
* Press **`Shift + K`** or **`Alt + K`** to remove a keyframe at the playhead.
* Press **`J`** to jump to the previous keyframe of the selected element.
* Press **`L`** to jump to the next keyframe of the selected element.
* The timeline scrubber renders **cyan diamond markers (`KEYFRAME_COL`)** indicating active keyframe positions.
* Keyframes interpolate smoothly per-frame using native easing curves (`easeInOutQuad`, `smoothstep`, `linear`).

### 6.3 Non-Destructive Undo / Redo
* **`Ctrl + Z`**: Rolls back the layout to the previous state snapshot.
* **`Ctrl + Shift + Z`** or **`Ctrl + Y`**: Re-applies undone changes.
* Backed by a 50-snapshot deep history stack. Snapshots are recorded automatically before any drag, rotation, nudge, or slider adjustment.

### 6.4 Precision Keyboard Nudging
* Hold **`Alt + Arrow Keys`** to nudge the selected element by **1 logical unit**.
* Hold **`Shift + Alt + Arrow Keys`** to nudge by **10 logical units**.
* Displays an on-screen coordinate toast badge (`Nudge: (x, y)`).

### 6.5 Magnetic Playhead Snapping
* Dragging or clicking the timeline scrubber magnetically snaps the playhead within **3 frames** of milestone markers or keyframe diamonds.
* Hold **`Shift`** while scrubbing to bypass magnetic snapping for precise single-frame inspection.

### 6.6 Property Inspector & Right-Click Reset
* Press **`Tab`** or **`S`** to toggle the Property Inspector panel.
* Live sliders auto-introspect numeric, boolean, and color parameters.
* **Right-Click Reset**: Right-click any slider, toggle, or color channel to instantly reset that property back to its default baseline.

### 6.7 Coordinate HUD & Presentation Mode
* Press **`H`** to toggle the top-left coordinate, screen pixel, world-space, and live color picker HUD.
* Escape Hierarchy:
  1. If an element is selected $\rightarrow$ **Deselects** the element.
  2. If the Property Inspector is open $\rightarrow$ **Hides** the Inspector.
  3. Otherwise $\rightarrow$ **Exits** the Visual Director.
* Press **`Q`** to exit the director directly at any time.

### 6.8 Layout Persistence (`Ctrl + S`)
* Press **`Ctrl + S`** to persist the active coordinates, sizes, rotations, properties, and keyframe tracks to `[scene_name]_layout.json`.
* Companion layout files are automatically discovered, loaded, and applied during `--preview`, `--render`, `--still`, and multi-core multiprocessing renders.

---

## 7. Multi-Scene Video Projects (`VideoProject`)

For full YouTube videos, courses, or documentary shorts spanning multiple scenes, use `VideoProject` to manage continuous previewing and parallel rendering:

```python
"""
project.py
Master multi-scene orchestrator
"""

from engine import VideoProject
from scenes.scene_1_intro import IntroScene
from scenes.scene_2_mechanics import MechanicsScene
from scenes.scene_3_outro import OutroScene

project = VideoProject(
    title="Classical Mechanics Masterclass",
    scenes=[IntroScene, MechanicsScene, OutroScene],
    output_file="mechanics_masterclass.mp4",
    audio_track="voiceover.mp3"  # Optional audio mux
)

if __name__ == "__main__":
    project.run()
```

### Commands:
```bash
# Preview the entire video continuously across all scenes in a single playback window:
python project.py --preview

# Render all scenes in parallel on all CPU cores and stitch into master MP4:
python project.py --render
```

* **Zero Re-encoding Loss**: Scenes are rendered as temporary MP4 chunks and joined losslessly via FFmpeg stream copy (`concat` demuxer).
* **Automatic Cache Management**: Intermediate chunk files are cleaned up automatically upon completion.

---

## 8. Troubleshooting & Common Pitfalls

### Pitfall 1: Double-Scaling Fonts or Layout Rects
* **Symptom**: Text appears microscopic (2–4px tall) or positioned off-screen during `--preview --sd` (480p), but looks fine at 1080p.
* **Cause**: Passing `int(size * sc)` to `self.get_font()` or multiplying `self.layout.rect().x * sc`.
* **Fix**: Pass unscaled 1080p logical numbers directly to `get_font("Inter", 32)` and use `self.layout.rect()` directly without scaling.

### Pitfall 2: Windows CP1252 Terminal `UnicodeEncodeError`
* **Symptom**: `UnicodeEncodeError: 'charmap' codec can't encode character '\u2713'` when running Python scripts in PowerShell or Windows CMD.
* **Cause**: Windows command shell defaults to legacy CP1252 codepage instead of UTF-8.
* **Fix**: Use ASCII safe markers (`[OK]`, `*`, `->`) in terminal output strings rather than non-ASCII checkmarks (`✓`) or degree symbols (`°`).

### Pitfall 3: Missing Layout Persistence in Video Render
* **Symptom**: Modifications made in `--edit` mode are visible in the editor, but the rendered MP4 file shows default initial positions.
* **Cause**: Did not press `Ctrl + S` in Visual Director, or scene manually overwrites object coordinates after `super().draw()`.
* **Fix**: Always press `Ctrl + S` to save layout to `[scene]_layout.json`. Ensure `self.layout.apply(f)` is allowed to configure object coordinates.

### Pitfall 4: State Leakage Across Frames
* **Symptom**: Video chunks jitter, particles teleport, or animations flicker when rendered with `-w auto`.
* **Cause**: Modifying a scene attribute inside `draw(f)` (e.g. `self.angle += 0.05`). Multiprocessing chunk workers render frames out of sequence.
* **Fix**: Calculate values strictly as a function of `f` (e.g. `angle = f * 0.05`).

### Pitfall 5: Playhead Jumping on Selection
* **Symptom**: Clicking on an element to move it jumps the timeline scrubber to frame 0 or the element's start frame.
* **Fix**: Our editor strictly decouples selection hit-testing from scrubber updates. Clicking on canvas elements or outliner items selects the object without changing `scrubber.current_frame`.

---

## 9. Automated Verification & Testing

The workspace includes a comprehensive automated verification suite validating all mathematical, physics, wave, and optical invariants.

Run the test suite at any time:
```bash
python test.py --test
```

### Verification Checklist:
* [x] **Rigid Body Kinematics & Gravity**: Parabolic projectile motion, restitution, and ground collisions.
* [x] **Hooke's Law Harmonic Oscillation**: Spring extension, compression, and damping mechanics.
* [x] **Simple & Double Chaotic Pendulum**: Runge-Kutta integration and chaotic trajectory trace buffer.
* [x] **Spring Chain Elastic Relaxation**: Multi-mass chain nodes and sag relaxation.
* [x] **Particle Systems & Explosions**: Poisson emitter lifespan, velocities, and radial burst dynamics.
* [x] **Snell's Law Optics & TIR**: Refractive index ray tracing, biconvex lens refraction, and total internal reflection.
* [x] **Specular & Spherical Mirror Reflection**: Law of reflection ($r = d - 2(d \cdot n)n$).
* [x] **Wave Dispersion & Fourier Superposition**: Dispersive wave propagation and destructive interference.
* [x] **Google Skia Subpixel Canvas**: Subpixel precision antialiased rendering across all visual elements.

---

## 10. Client Brand Color Architecture & Design Tokens

Every client workspace (`clients/<client_name>/`) maintains its design tokens in `_brand/palette.py`.

### 10.1 The Universal 5-Tier Token Structure
1. **Surfaces & Spatial Elevation (60% Canvas Baseline)**:
   - `COLOR_BG_VOID`: The root void baseline. In dark mode, always use tinted dark navy/obsidian (`(8, 12, 22)` to `(12, 16, 28)`), never raw `(0, 0, 0)`.
   - `COLOR_BG_CARD`, `COLOR_BG_SURFACE`, `COLOR_BG_ELEVATED`: Progressive lightness steps (+6 to +12 RGB) for cards and floating HUDs.
   - `COLOR_BORDER`, `COLOR_BORDER_HOT`: Structural container strokes.
2. **Brand Identity Accents (10% Focus Chromatic Energy)**:
   - `COLOR_BRAND_PRIMARY`: Hero signature color (e.g., Electric Cyan `(0, 229, 255)`).
   - `COLOR_BRAND_SECONDARY`: Supporting analog/complement (e.g., Royal Indigo `(54, 98, 246)`).
   - `COLOR_BRAND_TERTIARY`: Volumetric depth accent (e.g., Violet `(168, 85, 247)`).
   - `COLOR_ACCENT_GOLD`: Achievements, milestones, and theorems `(255, 215, 64)`.
3. **Semantic Feedback & Diagnostics**:
   - `COLOR_SUCCESS` (Green), `COLOR_WARNING` (Amber), `COLOR_ALERT` (Red), `COLOR_INFO` (Sky Blue).
4. **Hierarchical Typography Tokens**:
   - `COLOR_TEXT_HERO` `(255, 255, 255)`: Key metric figures and hero titles.
   - `COLOR_TEXT_PRIMARY` / `COLOR_TEXT_TITLE` `(240, 245, 255)`: Ice-tinted white for maximum contrast without eye strain.
   - `COLOR_TEXT_BODY` `(215, 225, 242)`: Paragraph text and standard formulas.
   - `COLOR_TEXT_MUTED` `(135, 155, 185)`: Captions, subtitles, and axes labels.
   - `COLOR_TEXT_FAINT` `(75, 92, 120)`: Background grid numbers and watermarks.
5. **Mathematical & Multi-Asset Visualization Ramps**:
   - `RAMP_PRIMARY`, `RAMP_HEATMAP`, `RAMP_SPECTRUM`: Pre-composed gradient lists for graphs, charts, and 3D manifold topologies.

### 10.2 Spatial 60-30-10 Composition Rule
- **60%**: Dominant Canvas Void & Ambient Atmospheres (`COLOR_BG_VOID`, `COLOR_BG_SURFACE`).
- **30%**: Structural Neutrals (`COLOR_BG_CARD`, `COLOR_BORDER`, `COLOR_TEXT_BODY`).
- **10%**: High-Energy Accent Accents (`COLOR_BRAND_PRIMARY`, `COLOR_ACCENT_GOLD`). Never exceed 10-15% screen coverage with high-saturation neon colors.

### 10.3 Multi-Tier Luminous Shading Contract
For glowing strokes, laser lines, or neon emblems in Skia:
- **Bloom**: Wide blur (`width = 24-32px`, `blur = 8-12px`, $\alpha = 80-130$)
- **Radiant Aura**: Mid glow (`width = 14-18px`, `blur = 2.5-4px`, $\alpha = 150-240$)
- **Chroma Core**: Saturated brand line (`width = 4.2-5.0px`, $\alpha = 255$)
- **Platinum Centerline**: Pin-sharp pure white core (`width = 1.8-2.2px`, $\alpha = 240-255$) to maintain definition at icon/mobile resolutions.

---

## 11. Studio Tool Selection, Clean Atmosphere & Shorts Visual Retention

Follow the production standards proven in `clients/gridnum/videos/all_of_maths/` for every landscape video and 9:16 Short.

### 11.1 Real Engine Tools Over Primitive Fakes (Mandatory Mapping)
Never approximate rich visuals with manual `draw_line_logical`, static `draw_progress_bar` boxes, or stacked `draw_card` prose walls when native engine modules exist:

| Need | ❌ Anti-Pattern (Do Not Do) | ✅ Studio Engine Tool (`all_of_maths` Standard) |
|---|---|---|
| **Function / Trend Curve** | Manual `draw_line_logical` axes + segment loop | `LineGraph` (`series=[{"func": ..., "fill": ..., "formula": ...}]`, dynamic `.progress`, `Tangent`, `Secant`, `ProjectionLines`, `IntersectionMarker`, `RiemannArea`) |
| **Comparisons / Metrics** | Static `draw_progress_bar` rectangles inside cards | `BarChart`, `Histogram` (animated height/particles-to-bins as in `scene_9.py`), `PieChart`, `Heatmap` |
| **Structured Rules / Truth Matrix** | Static cards with manual rows of `draw_text` | `Table` (`progress=ease_in_out(...)` row-by-row sweep, `bool_tint=True`, `use_math=True` as in `scene_6.py`) |
| **Equations & Highlighted Terms** | Plain `draw_text` approximations | `Formula` with `.write()`, `.render_glow()`, colored terms `#text(fill: rgb("#..."))` + `.get_bounds_of_color()` dynamic callouts (`scene_3.py`) |
| **Concept Loops / Graphs** | Hand-drawn 3 static cards + arrows | `NeuralNetworkBackground` with signal pulses, `NetworkTree`, `Circle2D` / `Arrow` / `AngleArc` morphs |
| **Depth & 3D Intuition** | Flat 2D box trying to imply depth | `Camera3D` + `Sphere3D`, `Torus3D`, `Cuboid3D`, `ParametricSurface3D`, or `VectorField` matrix shear (`scene_3.py`, `scene_4.py`, `scene_8.py`) |
| **Neuro / Medical / Bio Topics** | Generic circle diagrams for brain/organs | `engine.biology` & `engine.biology.human_anatomy` models + `draw_magnifying_loupe` / `draw_document_scanner` |
| **Concept / Callout UI** | Dictionary definition paragraphs (`draw_definition_box` prose) or stacked dull `draw_card` borders | Animated visual metaphors + crisp 1–3 word `Formula` / `render_sdf_card` badges + `draw_studio_glow` |

### 11.2 Clean Atmosphere Rule (No Muddy Vignettes)
* **Disable Dark Corner Vignettes on Grids & Splits**: Always initialize `MathGridBackground(..., vignette=False, spotlight=False)` (exact pattern in `all_of_maths/scene_2.py`..`scene_11.py`). Radial black `(0,0,0)` vignettes turn murky when clipped inside `split` panels or narrow 9:16 mobile frames.
* **No Seam Black Smears**: Keep `head_shadow_alpha=0.0` on `ShortsStageComposer.render()`. Achieve clean figure-ground depth using tinted void/surface separation (`COLOR_BG_VOID` vs `COLOR_BG_CARD`) and smooth optical `self.draw_studio_glow(...)` + 4-tier luminous strokes.

### 11.3 High-Budget Studio Visual Craft, Pacing, Camera & Typography Contract
Every 16:9 video and 9:16 Short must uphold these **studio animation standards**:
1. **Zero Overlapping Text, Clean Props & Sacred Title Zone (`No Collision`)**: Never allow headlines, `Formula` equations, axis labels, callouts, or visuals to touch or collide. Pre-check `Formula.get_width()` / `get_height()` and `font.measure()`, maintain `>= 24 px` separation between elements, and protect a **`>= 48–60 px` clearance gap below top headings**. On graphs (`LineGraph` / `Axes`), **ALWAYS position peak/dip/callout markers via exact `graph.coords_to_world(x_val, y_val)` data coordinates** instead of guessing raw offsets. Never draw stray/irrelevant decorative arrows pointing to empty space (`Arrow`s must connect specific elements cleanly).
2. **Right Bundled Fonts, Article-Free Headings, Readable Scale & Minimum Floor (`>= 22 px`)**:
   - Use **Display Headlines**: `Oswald-Bold.ttf` (`"Oswald"`, bold) at **`48–56 pt` (9:16)** or **`56–72 pt` (16:9)**. Never use articles (`"THE"`, `"A"`, `"AN"`) in math or science top headings unless strictly necessary (e.g., `"DERIVATIVE"`, `"DEFINITE INTEGRAL"`, never `"THE DERIVATIVE"`).
   - Use **Graph Axis & Data Labels**: **`Inter_24pt-Bold.ttf` (`"Inter"`)** with **`label_font_size >= 30–34`**, **`tick_font_size >= 24–28`**, **`value_font_size >= 34–38`** so graph text reads effortlessly on mobile screens.
   - Use **Numeric / Telemetry**: `FiraCode-Bold.ttf` / `JetBrainsMono-Bold.ttf`.
   - **Ban Tiny Unreadable Labels**: NEVER draw sub-`22 px` micro-text or tiny badges anyone would squint to read (e.g. pass `label=None, subtitle=None` on `draw_magnifying_loupe` so its `11px` miniature telemetry tag does not clutter the lens).
3. **Generous Box & Pill Padding (`>= 28–36 px` All Around)**: Measure exact inner text/Formula width and height (`w`, `h`) before sizing any `render_sdf_card` / `draw_card`, guaranteeing at least **`28–36 px` horizontal padding and `24–32 px` vertical padding** on all four sides plus `>= 24 px` spacing between inner title and inner body/formula lines.
4. **Normal Snappy Text Speed + Full-Ensemble Motion**: Never stretch short `.write()` reveals slowly over 3–6 seconds. Keep `.write()` snappy (`0.35s–0.85s`). Across longer spoken segments (`2.5s–6s`), animate the **entire ensemble** smoothly across `[start_s .. end_s]`—SDF card pop (`ease_overshoot`), heading lock, `.get_bounds_of_color()` keyword highlights, and visual transitions—anchored via `NarrationTimeline.find_phrase_span()`.
5. **Show Mechanisms With Big Centered Visuals — Ban Text Clutter & Definition Boxes**:
   - **NEVER put dictionary definitions (`draw_definition_box` prose), explanatory sentences, or dense clusters of small text on screen.** Voiceover explains; the screen **visually demonstrates the mechanism** with `70–85%` stage presence paired with only `1` bold heading (`<= 4` words) and `1–2` clean anchors (`>= 26–34 px`).
6. **True Optical Centering Inside Available Screen Bounds**: Center every composition visually inside its **unobstructed assigned space** (`(960, 540)` on `16:9`; horizontally balanced around **`x = 540.0`**, accounting for left Y-axis label overhang on `LineGraph`/`BarChart`, and vertically centered between title bottom and presenter/bottom UI margin — e.g. `~y = 605` in `split`, `~y = 890–920` in `full_visual` on `9:16`).
7. **Motivated Studio Camera Choreography (`Never Slam Into Titles`)**: Continuously animate motivated `self.camera` & `Camera3D` moves—smooth zooms anchored around the visual's **own center pivot (`_pivot_cam`)**, lateral pans (`all_of_maths/scene_1.py`), 3D orbits, and eased settles—clamped cleanly (`1.00x–1.06x` inside split panels) so lower objects NEVER drift up toward top headings.
8. **High-Craft Containers, Shapes & Magnified Zooms (`Zoomed > Original`)**: Style cards/shapes with `render_sdf_card` directional gradients, top-rim catchlights, `COLOR_BORDER_HOT` accents, `draw_studio_glow`, 4-tier luminous strokes, and crisp sharp-cornered gradient bar/histogram charts (strict 60-30-10 pop). Ensure every zoom effect (`draw_magnifying_loupe` / inset zoom) renders visibly **larger (`1.25x–1.60x`)** than the original source region.

### 11.4 Shorts-Specific Attention & Retention Choreography (9:16)
Mobile viewers decide whether to swipe within **1.0–1.5 seconds**. Engineer vertical visuals for instant clarity and continuous kinetic payoff:
1. **0–1.5s Visual Scroll-Stopper**: Frame `0..45` must show immediate big motion centered in the hero field (converging `PhysicsParticleField`/`StatelessParticle` burst, animated `LineGraph` / 3D mesh emergence, or bold kinetic contrast) — never an inert box fading in.
2. **1.5–2.5s Kinetic Cadence**: Never leave the stage visually static for `> 2.5s`. Evolve the visual smoothly (curve draw -> tracer orb peak -> tangent/callout accent -> camera push/orbit) while keeping text reveals quick and punchy (`0.35s–0.85s`).
3. **Visual Metaphor Over Card Walls**: Max **1 short title (`<= 4` words)** + **1–2 bold visual anchors** per beat alongside a large animated visual diagram. Ban multi-sentence cards, definition boxes, and small clutter text.
4. **Full-Canvas Vertical Utilization**: In `full_visual` beats, let the primary visual diagram dominate (`>= 70%` visual presence centered around `x = 540.0` inside safe vertical bounds `y = 175..1560`) with zero dead empty gaps or bloated text tables.
5. **Camera & Transition Velocity**: Combine world-space `self.camera` focus moves (with strict title clearance), `matrix_transform` warps (`scene_3.py`), and `ShortsStageComposer` mode switches (`full_character` <-> `split` <-> `full_visual`) anchored on phrase boundaries with `WhipPanTransition` / `ZoomCutTransition`.

---

*Keep this reference open during authoring. Always adhere to the 8 Non-Negotiable Core Invariants and Studio Production Standards.*


