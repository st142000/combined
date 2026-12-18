# Skill: Visual Assembler (`04_visual_assembler` — Phase 4)

## Purpose
Assemble visuals either via schema-valid `video_spec.yaml` compilation OR custom `GameScene` scripts (`clients/<client>/videos/` or `/shorts/`), profile bottlenecks, iterate on a fast 720p/30fps `--draft` proxy (attaching Phase 1 `audio/narration_clean.wav` whenever present while deferring SFX/music beds to Phase 5), and emit a passive `CueSheet` (`cues.json` / `.edl`).

---

## Trigger
Run during **Phase 4**, immediately after `03_beat_planner` emits `beat_sheet.json` or an anchored `SceneTimeline` plan.

---

## Inputs Required
| Field | Description |
|---|---|
| `beat_sheet` | Path to `<project_dir>/planning/beat_sheet.json` |
| `registry` | `engine/blocks/registry.json` |
| `palette` | Verified `clients/<client>/_brand/palette.py` |

---

## Step-by-Step Procedure

### Step 1 — Check Block Slot Compatibility
Read `engine/blocks/registry.json` (or run `python -m engine.blocks list`).
For each beat in `beat_sheet.json`:
1. Confirm `block` exists in `BLOCK_REGISTRY`.
2. Populate ONLY the documented `text_slots` and `extras` keys supported by that block.
3. Keep `text` concise so lines fit comfortably at `1080p`, `4K`, `9x16`, and mobile inspection widths:
   - Headlines: <= 8 words
   - Step / bullet items: <= 10 words per line
   - Code diffs: <= 14 lines
   - Formulas: valid Typst math string (`$...$`)

### Step 2 — Check Clean Draft Audio & Asset Preconditions
- **Attach Phase 1 Clean Narration to Drafts**: Whenever `<project_dir>/audio/narration_clean.wav` exists from Phase 1, ALWAYS attach it (`self.add_sound(AUDIO_CLEAN_PATH, start_frame=0, trim_silence=False)` in `GameScene`, or `audio: ../audio/narration_clean.wav` in `video_spec.yaml`) so `renders/draft.mp4` plays with synced clean voiceover for review. Keep SFX deferred to Phase 5 (`05_sfx_director.md`) and background music deferred to Phase 6 (`06_music_director.md`); only omit `audio` when no Phase 1 narration exists.
- If using `PuppetPresenterBeat`, confirm voice/audio only when explicitly requested (or let `SpeechSyncTrack` run seed-based neutral gesture sync).
- Check that no two consecutive beats use identical full-screen layouts without visual contrast (e.g. alternate `KineticHookTakeover` -> `StatCounterReveal` -> `ThreeStepCascade` -> `SystemArchDiagram`).

### Step 3 — Emit `<project_dir>/planning/video_spec.yaml`
Write `clients/<client>/videos/<slug>/planning/video_spec.yaml` (or `clients/<client>/shorts/<slug>/planning/video_spec.yaml`):
```yaml
deliverable: video
title: Gridnum Launch Explainer
client: gridnum
format: 16x9_1080p
fps: 30
preset: fast
default_transition: null
transition_duration_frames: 12

beats:
  - id: hook
    block: KineticHookTakeover
    duration_s: 3.0
    transition: whip_pan
    text:
      headline: "What if data could think?"
      subline: "Real-time intelligence at any scale."
```
If `narration_timeline.json` exists for anchored compilation, include:
```yaml
narration: ../audio/narration_timeline.json
```
and set `anchor:` + optional `lead_sec:` on each beat.

### Step 4 — Pre-Flight Validate (Zero Render Cost)
```bash
python -m engine.agents video_spec.yaml --validate-only
```
Confirm exit code `0` and `[PASSED]` in the Markdown validation report. Fix any missing blocks, invalid formats, or missing paths reported.

### Step 5 — Authoring Custom `GameScene` / Shorts & Studio Craft Standards
When building custom mathematical, physics, or presenter `GameScene` scripts (e.g. `clients/<client>/shorts/<short_slug>/short_1.py` or `clients/<client>/videos/<video_slug>/scenes/scene_1.py`), follow the production toolkit proven in `clients/gridnum/videos/all_of_maths/`:
- **Real Engine Modules & Clean Gridless Graphs (Zero Primitive Fakes)**:
  - **Graphs & Data**: Always use `LineGraph` (gradient fills, spline smoothing, `Tangent`, `Secant`, `ProjectionLines`, `IntersectionMarker`), `RiemannArea`, `Histogram`, `BarChart`, `PieChart`, `Heatmap`, and `NetworkTree` — NEVER fake plots with raw `draw_line_logical` loops or data comparisons with `draw_progress_bar`. Keep graph grid lines `False` by default (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`) unless the user specifically asks for grid lines.
  - **Visuals Over Text & Definition Boxes**: **NEVER put dictionary definitions (`draw_definition_box` prose paragraphs), explanatory sentences, or lots of small `14–20 px` text labels on screen.** Explain every concept through **large, centered animated visuals (`70–85%` stage presence)** — use `AnatomicalOrgan3D`, `Camera3D` meshes, `VectorField`, `Circle2D` / `Arrow` mechanics, `LineGraph` / `BarChart` comparisons, `Formula` callouts/equations (`.write()` at normal `0.35s–0.85s` speed, `.get_bounds_of_color()` highlights), and `render_sdf_card` glow shells paired with only 1 crisp title (`<= 4` words) and 1–2 bold focal anchors (`>= 24–32 px`).
  - **Anchored Writing & Clean Hierarchy (Zero Floating Letters / Zero Camera Swim)**: Keep `Formula.write(..., animation_style="spark_trace")` anchored cleanly to its baseline (`render_sc=1.0, off_y=0.0`), settle any backing SDF card before `.write()` begins, and pass `camera_drift=False` to `enable_micro_motion(...)` whenever `self.camera` is used inside screen-space cards/overlays so `handheld_drift` never floats `Formula` text relative to its card. Never nest pill boxes inside another card/dock (`PhraseChipRow` defaults to `boxed=False, dock=False` when used for borderless sans rows).
- **Clean Atmosphere Rule (Zero Muddy Vignettes)**: Set `MathGridBackground(..., vignette=False, spotlight=False)` (never smudge corners with black `(0,0,0)` vignettes, especially inside split panels), and pass `head_shadow_alpha=0.0` to `ShortsStageComposer.render()`. Build depth via clean void/surface contrast (`COLOR_BG_VOID` -> `COLOR_BG_CARD`), `NeuralNetworkBackground` pulses, `self.draw_studio_glow(...)`, and 4-tier luminous strokes (`Bloom -> Aura -> Core -> Centerline`).
- **Zero Overlap, Bounded Deforming Shapes, Exact `coords_to_world`, Edge-Aligned Polygon Side Labels, Article-Free Headings, Clean Props & Generous Box Padding**: Pre-check `Formula.get_width()` / `get_height()` and `font.measure()`, maintain `>= 24 px` element gaps and **`>= 48–60 px` headroom below top headings**, partition panels containing both deforming visuals and bottom boxes via `draw_studio_panel(..., return_layout=True)` + `stack_centers_logical(...)` and clamp worst-case deformed geometry inside its diagram sub-rect so shapes never touch or cross onto bottom boxes/pills (inspect peak deformation frames!), never put articles (`"THE"`, `"A"`, `"AN"`) in math/science top headings unless strictly necessary (`"DERIVATIVE"`, `"DEFINITE INTEGRAL"`), place graph annotations strictly via **`graph.coords_to_world(x, y)`** (never guessed offsets), always center triangle/rectangle/polygon side labels at each side's midpoint rotated upright in the exact direction of that side (`side_names` / `rotate_side_labels=True`, `[-90°, +90°)`), remove any stray/irrelevant decorative arrows, give every `render_sdf_card` / `draw_card` **`>= 28–36 px` inner padding on all 4 sides**, and ban tiny `< 22 px` unreadable text (pass `label=None, subtitle=None` on `draw_magnifying_loupe`). Use `Oswald-Bold` (`48–56 pt` on 9:16) for headlines and `label_font_size >= 30–34`, `tick_font_size >= 24–28`, `value_font_size >= 34–38` on `LineGraph` / `BarChart`.
- **Animate All Graphs, Shapes & UI Elements With Studio Narration Pacing**: Always animate every graph (`progress`, `axes_progress`, `graph_progress`, `curve_progress`, `overlay_progress`, `axes_duration`, `graph_duration`, tracer orbs), shape (`Circle2D`, `Arrow`, `AngleArc`, 3D meshes, `render_sdf_card`), and `UIRenderer`/UI element whenever animation is available—never leave supported elements frozen. For **all** graphs (`LineGraph`, `BarChart`, `Histogram`, `ScatterPlot`, `PolarGraph`, `RiemannArea`, `Locus`), strictly sequence **`axes lines -> ticks & labels -> plotted data (curves with glowing head dot / bars rising smoothly from 0 height / bins / points) -> tangent/overlays`** (via unified `progress` with `axes_duration` + `graph_duration` or non-overlapping `axes_progress` completed before `graph_progress` / `curve_progress` starts). Keep individual text `.write()` / card / UI entrances crisp (`0.35s–0.85s`) and pace diagram/curve evolutions (`0.6s–1.8s` draws or smooth clause-synced motion) to `NarrationTimeline.find_phrase_span()` and `SceneTimeline.schedule_on_phrase()`—never unrealistically slow or static—so the finished video/Short feels like a top animation studio production.
- **Optical Centering Inside Assigned Unobstructed Screen**: Design compositions visually centered inside whatever stage bounds are assigned (`(960, 540)` on `16:9`; horizontally balanced around **`x = 540.0`** accounting for left Y-axis margins on graphs, vertically centered at `~605` in `split` or `~890–920` in `full_visual` on `9:16` with `<= 780–800 px` safe width clearing `x > 940` Shorts UI icons).
- **Motivated Studio Camera Choreography (`Never Slam Into Titles`)**: Continuously animate `self.camera` / `Camera3D` moves like a studio director—lateral pans (`scene_1.py`), board zoom-ins centered on the diagram's own focal pivot (`scene_3.py`), smooth 3D orbits, and eased settles. Clamp split-stage zooms safely (`1.00x–1.07x`) and NEVER apply naive vertical `cam_y` shifts that push lower graphics into a fixed top heading.
- **High-Craft Boxes, Shapes & Attention Colors**: Use `render_sdf_card` directional gradients, top-rim catchlights, `COLOR_BORDER_HOT` active emphasis vs muted inactive chrome, `draw_studio_glow`, 4-tier luminous strokes, and `rounded >= 12` gradient-filled charts with strict 60-30-10 color contrast.
- **True Magnified Zooms (`Zoomed > Original`)**: Whenever using `draw_magnifying_loupe`, inset zoom cards, or `draw_scaled_surface`, render the magnified view visibly **larger (`1.25x–1.60x` on screen / `zoom >= 1.35` with proportional lens radius)** than the original detail—never crop or shrink zoomed content smaller than the original.
- **9:16 Shorts & 16:9 Studio Director Blocking (`Center / Left-Right / Dual-Flanking Presenter Rule`)**: Hook frames `0..45` with immediate centered kinetic visual motion, evolve visuals smoothly every `1.5–2.5s`, resolve presenter rooms via `resolve_background("<client>", width=self.render_w, height=self.render_h, scale=self.scale)` with `PuppetCharacter` crossing the ~58.5% split horizon, and switch modes (`full_character` / `split` / `full_visual`) on phrase boundaries (`ShortsStageComposer.add_segments_from_beats(...)` + `WhipPanTransition` / `ZoomCutTransition`). Act as a high-budget studio director across BOTH Shorts and 16:9 videos: build genuine full-stage animated diagrams whenever the concept warrants them, and for **any length or frames (`>= 1.8–2.0s`) lacking genuine standalone visuals**, NEVER pad with weak filler cards, static bare text, or dark void—choose the cleanest studio blocking for that moment using the talking character: **(1) Centered Solo Anchor** (medium push-in), **(2) Centered Character + Small Animations/Text on Both Left & Right Sides (or One Side)** (`scene_3.py` Beat 4A), or **(3) Character Positioned Left/Right With Small Animations/Text on the Opposite Half** (`scene_3.py` Beat 1), transitioning seamlessly into full center diagrams when warranted and avoiding `< 1.8s` flash cuts.
- **Stateless `-w auto` Safety**: Pre-bake stateful physics (`RigidBody.bake()`, `Pendulum.bake()`) and use `PhysicsParticleField.evaluate_at(t)` / closed-form `StatelessParticle` so worker chunks render identically out of order.
- **Pedagogy & Investigative Overlays**: Link equation spark reveals directly to `geometry/` (`angle_arc`, `arrows`, `riemann`, `surfaces`) and use `draw_magnifying_loupe` / `draw_scanner_overlay` / `draw_document_scanner` cleanly without obscuring neighboring labels.
- **No Dead Air**: Call `self.enable_micro_motion(preset="subtle", particle_field=dust, analyzer=az)` in `setup()` and `mm = self.micro_motion(frame)` in `draw()` so camera drift/orbit and particle twinkle breathe during pauses.
- **Clean Frame Rule (Never Add Unrequested Labels, Captions, Timestamps, or Sound Animations)**: Unless the user **specifically asks** for them, **NEVER** draw client identity pills/badges (`draw_pill` / `draw_badge` chrome), synced caption/subtitle boxes, video timestamp/playback progress bars (`draw_progress_bar`), or visible sound animations (`draw_audio_waveform`, `draw_activity_indicator`, spectrum bars). Pass `draw_caption` to `ShortsStageComposer.render()` ONLY for topical/conceptual beat graphics, or omit `draw_caption` altogether.
- **3D + 2.5D Character Standard, Host Identity/Wardrobe Split, Studio Lighting & Meaning-Synced Expressions (Anchors & Solo Presenters)**:
  - Always instantiate `PuppetCharacter(..., use_gl=True)` with `enable_3d_body=True` and `enable_25d=True` (never override `use_gl=False`, `enable_3d_body=False`, or `enable_25d=False`).
  - **One Host Identity + Video-Level Wardrobe + Scene-Level Studio Lighting**: Keep face, hair, skin tone, body proportions, and signature glasses locked in `clients/<client>/_brand/characters.py`—NEVER override `glasses_color`, `hair_color`, `skin_tone`, `face_shape`, or `body_type` inside scene files. Select wardrobe once per video via `resolve_character_config(..., wardrobe={"outfit": ..., "accent_color": ...})` (or a shared video helper in `_shared.py`, keeping garments low-chroma across every scene of that video) and ALWAYS render talking characters through `draw_studio_composited_character(...)` (or `ShortsStageComposer`) with scene/beat-matched `key_rim_color`, `fill_rim_color`, and `ambient_rgb`.
  - Talking or anchoring characters MUST look into the camera toward the viewer (`eye_contact_camera=True`, automatic talking VOR pupil counter-rotation across `head_yaw` / `yaw_sway` during `speak_at()` / `talk_at()` / `set_talk_state()`), whereas general non-talking `head_yaw` poses naturally look in the head's turned direction. **Narration-First Gesture & Stillness Rule (`all_of_maths` Standard)**: Whenever using a presenter in ANY video or Short, ALWAYS inspect/analyze the narration first (always pass `transcript_json=<timeline.json>` and a deterministic scene `seed` to `SpeechSyncTrack` so pause spans, sentence punctuation including `.`/`।`/`?`/`!`, and semantic clauses drive choreography). Keep arm/hand movement **restrained and similar in magnitude to `clients/gridnum/videos/all_of_maths/scenes/`** (never over-animated or continually bobbing): arm/hand strokes must launch *into* spoken phrases, match semantic intent (open offers on questions, left/right alternation on contrasts, crisp holds during `< 1.25s` pauses, calm rest settles on `>= 1.25s` breaks), and stay genuinely still (`0 deg/s` core pause velocity) during silent gaps. **Never freeze a presenter on a single constant expression dict across emotional turns**: parse the narration transcript/`narration_timeline.json` phrase windows cleanly via `SpeechSyncTrack.sample_expression(t_sec)` (or `char.blend_expressions()` / `set_continuous_expression(weights, smile_bias=..., lock_thinking_arm=True)`) BEFORE `speak_at(..., gestures=True, nod=True, blink=True, lock_lower_body=True)` so brows, eyelids, and smile react accurately without hard `set_expression()` pops. For stateless mid-scene pose transitions (`"neutral"`, `"explaining"`, `"waving"`, `"thinking"`, `"hips"`, `"crossed"`, `"point_right"`, `"point_left"`), prefer `char.blend_poses(pose_a, pose_b, t)` (`6t^5 - 15t^4 + 10t^3`) and continuous `point_at(..., weight=w)` / `animate_idle(..., thinking_weight=w)` blends over abrupt snaps; when driving from `MocapClip`, always call `.smooth()` before `.save()` / `apply_mocap_at()`. Ensure `<audio>.lipsync.json` matches the clean WAV duration (`<= 0.25s`, generated with `-r phonetic` for non-ASCII/Hinglish), and avoid off-camera `look_at()` targets during solo presenter speech unless characters are staged in dialogue with each other.
- **Passive Cue Sheet Recording**: Set `self.auto_cue_sheet = True`, attach clean Phase 1 narration (`if os.path.exists(AUDIO_CLEAN_PATH): self.add_sound(AUDIO_CLEAN_PATH, start_frame=0, trim_silence=False)`) for `--draft` playback without attaching SFX/music beds yet, pass `cue_timeline=self.timeline` to `Formula.write()`, log transitions (`transition.log_to_timeline(self.timeline, ...)`), ingest baked physics events (`self.timeline.ingest_physics_events(...)`), and export `self.export_cue_sheet("<project_dir>/cues/cues.json")`.

### Step 6 — Profile Early, Iterate with `--draft` & Run Mandatory Side-by-Side Audio+Video Sync Audit
1. **Catch quadratic rebuilds or heavy frames first**:
   ```bash
   python my_scene.py --profile-sample 24
   ```
2. **Verify timing & sync on 720p/30fps proxy** (sticky bypass disables DoF, post-processing, and motion blur even if `setup()` enables them):
   ```bash
   python my_scene.py --preview
   python my_scene.py --draft -o <project_dir>/renders/draft.mp4
   ```
3. **Mandatory Side-by-Side Audio+Visual Sync Verification (Whenever Narration Audio Exists)**:
   - Never assume `narration_timeline.json` / `scene_<N>_timeline.json` word timestamps match the spoken audio verbatim (especially on long multilingual/Hinglish or TTS tracks where aligner timestamps can drift by several seconds). Whenever building or tuning beat triggers, cross-check `SceneTimeline` / beat anchors against actual speech bursts and word timestamps (`faster_whisper` `word_timestamps=True` on `<project_dir>/audio/narration_clean.wav` or `scene_<N>_clean.wav`).
   - Upload the rendered `<project_dir>/renders/draft.mp4` (`video/mp4`) to **multimodal Gemini (`gemini-3.8-flash` via Vertex AI ADC `genai.Client(enterprise=True, project=DEFAULT_PROJECT_ID, location=DEFAULT_LOCATION)`)** to watch and listen to audio + visuals **side-by-side** across every beat:
     - Confirm each visual reveal, highlight, equation step, and title change fires tightly with its spoken keyword (no early pops, no trailing lag).
     - Confirm animated concepts, cards, and callouts hold cleanly through the **end of the spoken sentence / closing silence tail** (zero premature fade-outs mid-word).
     - Confirm presenter lip-sync, eye contact, emotional expressions, and **arm/hand motion vs. pause stillness** stay aligned with what is being spoken (restrained `all_of_maths` gesture level during speech, crisp stillness during pauses).
   - Inspect keyframe PNGs in `scratch_frames/` (`ffmpeg` + `read_file`) to catch text overlap or framing issues, delete `scratch_frames/` once done, and fix + re-render `--draft` + re-audit until **zero sync errors remain** before sharing the draft for user approval or promoting to `--fhd` / `--master`.
4. **Once `--draft` visuals & A/V sync are approved (or compile block spec):**
   - Custom `GameScene`: promote to full-res visual render before Phase 6 final audio muxing:
     ```bash
     python my_scene.py --fhd -w auto --benchmark -o <project_dir>/renders/visual_only.mp4
     # Or 4K/60fps:
     python my_scene.py --master -w auto --benchmark -o <project_dir>/renders/visual_only.mp4
     ```
   - Declarative block spec:
     ```bash
     python -m engine.agents <project_dir>/planning/video_spec.yaml -o <project_dir>/renders/visual_only.mp4
     ```
Clean up any temporary scratch test renders inside `scratch/` before moving to Phase 5 (`05_sfx_director`) / Phase 6 (`06_music_director`) / Phase 7 (`07_qa_reviewer`).
