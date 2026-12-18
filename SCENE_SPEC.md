# Custom Video & Animation Engine — Scene Specification Guide (`SCENE_SPEC.md`)

This specification defines the standard authoring protocol for creating educational videos, animations, and YouTube Shorts in this repository. It provides a standardized **Scene Brief Template**, **Canonical Production Skeletons** (16:9 Landscape & 9:16 Shorts), and the **AI Quality Checklist** to ensure high visual quality, zero scaling bugs, and smooth preview/director integration.

For complete class hierarchies, method signatures, and shader options, refer to [`API_REFERENCE.md`](file:///API_REFERENCE.md).

---

## 1. The Standard Scene Brief Template

When planning a new scene or prompting an AI to generate animation code, copy and complete this brief template. Providing explicit frame timestamps and layout anchors ensures first-time accuracy without iteration loops.

```markdown
# SCENE BRIEF: [Project Name] - Scene [Number]: [Scene Title]

### 1. Scene Metadata
- Target File: clients/[client_name]/[project_name]/scenes/scene_[n].py (or shorts/short_[n].py)
- Aspect Ratio: [16:9 Landscape (1920x1080) | 9:16 Shorts (1080x1920)]
- Duration: [e.g. 15.0 seconds]
- Framerate: 30 FPS
- Total Frames: [e.g. 450 frames]
- Post-Processing: [Cinematic / Cyberpunk / Subtle / None]

### 2. Aesthetic Theme & Palette
- Background: [e.g. NeuralNetworkBackground / StarField / MathGrid / Solid Dark]
- Base BG Color: (12, 16, 28)
- Primary Accent: [e.g. (0, 160, 255) Cyan Glow]
- Secondary Accent: [e.g. (120, 80, 255) Neon Violet]
- Text Colors: Title (235, 242, 255), Body (218, 228, 245), Muted (150, 170, 200)
- Highlight / Alert: [e.g. (255, 200, 60) Gold / (255, 95, 86) Coral Red]

### 3. Audio & SFX Cues (OPTIONAL — Leave empty unless explicitly requested)
> [!IMPORTANT]
> **Visuals-First Rule**: Unless the user specifically requests audio or sound design, **DO NOT attach audio or SFX**. Focus 100% on crafting and perfecting the visuals first. Audio is added as a separate pass only when requested.
- (Leave empty by default — only populate if user explicitly asks for audio)

### 4. Interactive Layout Anchors (Visual Director)
- "title_pos": Screen position of the primary headline
- "main_panel": Rect bounds for central content card / diagram
- "hero_mobject": Position of central character, formula, or visual rig
- "callout_box": Screen bounds for popup tooltip or definition badge

### 5. Narrative Phases & Timeline Beats
- Phase 1 (Frames 0 -> 90 / 0.0s -> 3.0s): [Hook / Intro - Title enters, background activates]
- Phase 2 (Frames 90 -> 240 / 3.0s -> 8.0s): [Core Concept - Formula/Diagram materializes, labels typewriter in]
- Phase 3 (Frames 240 -> 390 / 8.0s -> 13.0s): [Climax / Mutation - Visual transformation, glowing pulse, error strike]
- Phase 4 (Frames 390 -> 450 / 13.0s -> 15.0s): [Resolution / Outro - Fade out or transition to next scene]

### 6. Key Entities & Visual Elements
- Latex Formula: [e.g. r"E = mc^2" rendered with MFormula]
- Diagrams/Graphs: [e.g. Node-link graph or function plot]
- UI Components: [e.g. UI_Renderer glassmorphism card, terminal prompt]
```

---

## 2. Canonical Production Skeletons

Every scene script must adhere to the **Stateless `setup()` + `draw(f)` Architecture**. 

### 2.1 Landscape (16:9 — 1920×1080) Canonical Skeleton

Use this template for YouTube long-form, course modules, and standard presentations:

```python
"""
videos/[project_name]/scene_[n].py
Description: [Brief description of the scene]
"""

import sys, os, math, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from engine import GameScene, render_scene, Surface, Rect, draw, transform, SRCALPHA
from engine.constants import LOGICAL_W, LOGICAL_H
from engine.environment import NeuralNetworkBackground  # Or MathGridBackground, StarField
from engine.ui import UI_Renderer
from engine.shaders import PostProcessingConfig

# ── Render Configuration ──────────────────────────────────────────────────────
RENDER_MODE  = "FHD"     # "SD" (480p), "HD" (720p), "FHD" (1080p), "2K" (1440p), "4K" (2160p)
FPS          = 30
DURATION     = 15.0      # Seconds
TOTAL_FRAMES = int(DURATION * FPS)

# ── Timeline Beats (Frames) ───────────────────────────────────────────────────
T_START      = 0
T_TITLE_IN   = int( 0.0 * FPS)
T_HERO_IN    = int( 2.5 * FPS)
T_ACTION     = int( 6.0 * FPS)
T_FADE_OUT   = int(13.5 * FPS)
T_END        = TOTAL_FRAMES

# ── Color Palette ─────────────────────────────────────────────────────────────
C_BG         = ( 12,  16,  28)
C_PANEL_BG   = ( 18,  24,  40)
C_CYAN_GLOW  = (  0, 160, 255)
C_ACCENT     = (120,  80, 255)
C_WHITE      = (235, 242, 255)
C_MUTED      = (150, 170, 200)


class MainScene(GameScene):
    fps = FPS
    duration = DURATION
    bg_color = C_BG

    def setup(self):
        # 1. Post-Processing (Visuals-First: Do NOT attach audio unless explicitly requested)
        self.set_post_processing(True, PostProcessingConfig.cinematic())

        # 2. Canvas & Systems (Instantiate ONCE in setup)
        sc = self.scale
        self.bg_system = NeuralNetworkBackground(width=self.W, height=self.H, scale=sc)
        self.ui = UI_Renderer(self.screen)

    def draw(self, f: int):
        """
        PURE STATELESS FRAME RENDERER.
        Must compute visual state strictly as a function of timeline state.
        self.f (frame), self.t (time in seconds), and self.progress (0.0 to 1.0)
        are automatically populated before draw() is called.
        """
        self.clear()

        # ── Step 1: Draw Background ───────────────────────────────────────────
        self.bg_system.draw(self.screen, f)

        # ── Step 2: Interactive Layout Anchors (Clean Logical Coordinates) ────
        title_pos  = self.layout.logical_pos("title_pos", default=(960, 140))
        panel_rect = self.layout.logical_rect("main_panel", default=(360, 240, 1200, 620))

        # ── Step 3: Cinematic Easing & Timeline Progress ───────────────────────
        title_prog = self.anim_sec(0.0, 1.2, ease="out3")
        hero_prog  = self.anim_sec(1.0, 2.2, ease="out3")
        fade_out   = self.fade_sec(0.0, DURATION, in_s=0.0, out_s=1.0)

        # ── Step 4: Render UI & Panel (Auto-Scaling Glassmorphism Card) ────────
        if hero_prog > 0:
            self.draw_card(
                rect=panel_rect,
                bg_color=C_PANEL_BG,
                border_color=C_CYAN_GLOW,
                border_radius=16,
                border_width=1.5,
                alpha=hero_prog * fade_out,
            )

        # ── Step 5: Studio Typography (Direct Logical Coords with Drop Shadow) ─
        if title_prog > 0:
            self.draw_text(
                text="EDUCATIONAL CONCEPT TITLE",
                pos=(title_pos[0], title_pos[1] + (1.0 - title_prog) * 30),
                font="Inter",
                size=48,
                color=C_WHITE,
                anchor="center",
                alpha=title_prog * fade_out,
                shadow=True,
            )

        # ── Step 6: Telemetry HUD Badge ───────────────────────────────────────
        self.draw_badge(
            text=f"TIME: {self.t:4.2f}s / {DURATION:4.2f}s",
            pos=(1920 - 40, 30),
            anchor="topright",
            alpha=0.85
        )


if __name__ == "__main__":
    MainScene.run()
```

---

### 2.2 YouTube Shorts & Mobile Portrait (9:16 — 1080×1920) Dynamic 3-Mode Blueprint

Use **`ShortsStageComposer`** (`engine.scene`) + **`StudioRoomBackdrop`** (`engine.environment`) inside `clients/<client>/shorts/<short_slug>/short_1.py`:
- **Asymmetric Split (`split_ratio=0.585`)**: Top ~58.5% animation stage (`MathGrid`/`Paper`/3D) + bottom ~41.5% grounded studio room (`StudioRoomBackdrop`) with the foreground presenter's head/shoulders overlapping the split horizon cleanly.
- **Dynamic Beat Switching**: Alternate across `full_character` (eye-contact hook/punchline), `split` (teaching stage), and `full_visual` (proof spotlight) driven by `SceneTimeline.schedule_on_phrase()` / `silence_gaps`.
- **Platform Safe Zone (`SHORTS_SAFE_RECT = (56, 175, 884, 1385)`)**: Keeps titles, formulas, captions, and progress bars clear of top headers (`<175px`), right action buttons (`>940px`), and bottom TikTok/Reels overlays (`>1560px`).

```python
"""
clients/<client>/shorts/<short_slug>/short_1.py
9:16 Vertical Dynamic Presenter + Animation Short
"""

import math, os, sys

# Depth-safe engine root discovery
_root = os.path.abspath(__file__)
while _root != os.path.dirname(_root):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "engine")):
        if _root not in sys.path:
            sys.path.insert(0, _root)
        break

from engine import GameScene
from engine.audio import AudioAnalyzer, SpeechSyncTrack
from engine.characters import CharacterConfig, PuppetCharacter
from engine.environment import StarField, StudioRoomBackdrop
from engine.scene import SHORTS_SAFE_RECT, ShortsStageComposer, WhipPanTransition

SHORT_DIR = os.path.dirname(os.path.abspath(__file__))


class ShortScene(GameScene):
    LOGICAL_W = 1080
    LOGICAL_H = 1920
    aspect_ratio = "9:16"
    bg_color = (8, 12, 22)

    def __init__(self, **kwargs):
        kwargs.setdefault("width", 1080)
        kwargs.setdefault("height", 1920)
        super().__init__(**kwargs)

    def setup(self):
        self.top_bg = StarField(width=self.render_w, height=self.render_h)
        self.room_bg = StudioRoomBackdrop(width=self.render_w, height=self.render_h, preset="podcast_studio", scale=self.scale)
        self.timeline.load_narration(os.path.join(SHORT_DIR, "audio", "narration_timeline.json"))

        vo = os.path.join(SHORT_DIR, "audio", "narration_clean.wav")
        self.analyzer = AudioAnalyzer(audio_path=vo if os.path.exists(vo) else None, fps=self.fps)
        self.speech_track = SpeechSyncTrack(audio_path=vo if os.path.exists(vo) else None, duration=self.timeline.total_seconds or 15.0)
        self.character = PuppetCharacter(scale_factor=640, config=CharacterConfig(enable_25d=True, drop_shadow=True))

        self.stage = ShortsStageComposer(split_ratio=0.585, transition_s=0.42)
        self.stage.add_segment("full_character", 0.0, label="hook")
        self.stage.add_segment("split", anchor_phrase="observe", timeline=self.timeline, cut_transition=WhipPanTransition(), label="split")
        self.stage.add_segment("full_visual", anchor_phrase="because", timeline=self.timeline, label="climax")
        self.enable_micro_motion(preset="subtle", analyzer=self.analyzer)

    def draw(self, f: int):
        _ = self.micro_motion(f)
        self.clear()
        self.character.animate_idle(self.t)
        self.character.speak_at(self.t, self.speech_track, gestures=True, blink=True)

        sx, _, sw, _ = SHORTS_SAFE_RECT
        self.stage.render(
            self, self.t,
            draw_top_bg=lambda surf, st: self.top_bg.draw(surf, f),
            draw_bottom_bg=lambda surf, st: self.room_bg.draw(surf, f, time_sec=self.t, y_top=st.split_y * self.scale),
            character=self.character,
            draw_caption=lambda surf, st: self.draw_progress_bar(rect=(sx, 1550, sw, 6), progress=self.progress, fill_color=(56, 189, 248)),
        )


if __name__ == "__main__":
    ShortScene.run()
```

---

## 3. The 7 AI & Developer Production Guardrails

Before running a scene or committing code, verify your implementation against these 7 mandatory rules:

### Guardrail 1: Strict Stateless Purity in `draw(f)`
* ❌ **FORBIDDEN**: Incremental frame accumulation:
  ```python
  # FATAL BUG: Breaks timeline scrubbing, seeking, and director preview
  self.x += self.speed
  self.particles.append(Particle())
  ```
* ✅ **MANDATORY**: Pure functional computation from frame `f`:
  ```python
  curr_x = x_start + speed * f
  prog = self.ease_out3(self.tp(f, T_START, T_START + 30))
  ```

### Guardrail 2: Master Scaling Matrix Compliance (Never Double-Scale)
* ❌ **NEVER scale font sizes**:
  - `self.get_font("font.ttf", int(44 * sc))` ➔ **BUG!** Text shrinks to illegible speck in preview.
  - Correct: `self.get_font("font.ttf", 44)`.
* ❌ **NEVER scale `self.layout` coordinates**:
  - `rect = self.layout.rect("name"); blit(surf, (rect.x * sc, rect.y * sc))` ➔ **BUG!**
  - Correct: `rect = self.layout.rect("name"); blit(surf, rect.topleft)`.
* ✅ **MANDATORY**: Scale manual 2D screen-space drawing primitives:
  - `draw.rect(surf, col, rect, border_radius=int(16 * sc))`
  - Line thickness: `max(1, int(3 * sc))`
  - Text row vertical stepping: `curr_py += int(48 * sc)`

### Guardrail 3: Engine-Driven Frame Dispatch
* ✅ **MANDATORY**: Implement `setup(self)` for one-time initialization and `draw(self, f: int)` for per-frame rendering.
* The engine automatically drives the timeline frame loop, frame bounds, and parallel worker chunk distribution internally.

### Guardrail 4: Interactive Layout Anchors (`self.layout`)
* Expose key positions and bounding boxes through `self.layout.pos()` and `self.layout.rect()` with logical 1080p defaults.
* This unlocks instant visual tweaking via the `--edit` Visual Director.

### Guardrail 5: Memory Allocation Hygiene
* Instantiate background systems (`StarField`, `NeuralNetworkBackground`), large fonts, and asset images inside `setup()`, **never inside `draw()`**.
* Creating objects per-frame triggers Python Garbage Collector pauses, resulting in preview stutter.

### Guardrail 6: Visuals-First Protocol (No Default Audio)
* ❌ **NEVER ATTACH AUDIO BY DEFAULT**: Unless the user specifically and explicitly requests sound effects or audio design, **DO NOT attach any audio files (`self.add_sound()`)**.
* ✅ **MANDATORY**: Focus 100% of initial development on creating fluid, crisp, and high-impact visual animations, layouts, typography, and motion design. Audio is strictly added in a secondary pass only if the user explicitly asks for it.
* **If audio is explicitly requested later**: Register sound effects inside `setup()` using `self.add_sound(filename, start_frame=T_EVENT, gain_db=0.0)`. Never invoke audio playback inside `draw()`.

### Guardrail 7: Workspace Cleanliness & Temporary Artifacts
* Test frame renders (`scratch/`, `eval/`, `scratch_frames/`) must be removed after visual verification.
* Never commit `.mp4` test renders into the workspace repository.

---

## 4. End-to-End Production Execution Workflow

Follow this 5-step lifecycle when developing animation scenes:

```mermaid
graph TD
    A[Step 1: Fill Scene Brief Template] --> B[Step 2: Generate Python Scene using Golden Skeleton]
    B --> C[Step 3: Fast Interactive Preview & RAM Buffer]
    C --> D[Step 4: Visual Director Layout Alignment]
    D --> E[Step 5: High-Speed Multiprocess Final Render]
```

### CLI Resolution Presets & Command Playbook:

| Preset Flag | Aliases | Landscape (16:9) | Shorts / Portrait (9:16) | Typical Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **`--sd`** | `--480p`, `--dev` | **854 × 480** | **540 × 960** | Rapid live preview & quick prototyping drafts |
| **`--hd`** | `--720p` | **1280 × 720** | **720 × 1280** | Balanced preview & lightweight web sharing |
| **`--fhd`** | `--1080p`, `--final` | **1920 × 1080** | **1080 × 1920** | Standard Full HD production deliverable (Default) |
| **`--2k`** | `--1440p`, `--qhd` | **2560 × 1440** | **1440 × 2560** | 2K Quad HD for crystal-clear YouTube VP9/AV1 ingest |
| **`--4k`** | `--2160p`, `--uhd` | **3840 × 2160** | **2160 × 3840** | 4K Ultra HD broadcast master & pristine still graphics |

1. **Fast Real-Time Preview (SD 480p or HD 720p)**:
   ```bash
   python videos/my_topic/scene_1.py --preview --sd
   python videos/my_topic/scene_1.py --preview --hd
   ```
   - Press **`Space`** to Play/Pause.
   - Click and drag the timeline scrubber to inspect transitions.
   - Press **`B`** to trigger RAM Preview buffering (locks playback to 30 FPS).
   - Press **`F5`** / **`Ctrl+R`** to hot-reload after code edits.

2. **Interactive Visual Director (Layout Mode)**:
   ```bash
   python videos/my_topic/scene_1.py --edit --sd
   ```
   - Visually drag text, cards, and hero elements on screen.
   - Adjust spacing and export `scene_1_layout.json` automatically.

3. **Production Multiprocess Render (FHD 1080p / 2K / 4K Ultra HD)**:
   ```bash
   # 1080p Full HD with ModernGL Cinematic Shaders on all CPU cores:
   python videos/my_topic/scene_1.py --fhd -w auto --post

   # 1440p (2K Quad HD):
   python videos/my_topic/scene_1.py --2k -w auto --post

   # 4K Ultra HD (3840x2160 Landscape or 2160x3840 Shorts):
   python videos/my_topic/scene_1.py --4k -w auto --post
   ```

4. **Pristine 4K Still Photo / Graphic Export** (for thumbnails & infographics):
   ```bash
   # Export frame 120 directly as a 4K PNG with cinematic shaders:
   python videos/my_topic/scene_1.py --4k --still 120 --post
   ```

5. **Purge LaTeX / Formula SVG Cache** (if formulas are updated):
   ```bash
   python videos/my_topic/scene_1.py --clean-cache
   ```
