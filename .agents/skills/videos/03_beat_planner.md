# Skill: Beat Planner (`03_beat_planner` — Phase 3)

## Purpose
Transform a narration transcript and Phase 1 `narration_timeline.json` into a structured `beat_sheet.json` (for block compiler flows) OR a phrase-anchored `SceneTimeline` plan (for custom `GameScene` videos and 9:16 Shorts), enforcing high-retention pacing and zero dead air.

---

## Trigger
Run during **Phase 3**, immediately after `01_narration_ingest` emits `narration_timeline.json` and `02_brand_ingest` verifies the client palette.

---

## Inputs Required
| Field | Description |
|---|---|
| `script` | Full spoken narration prose |
| `narration_timeline` | Path to `<project_dir>/audio/narration_timeline.json` |
| `registry` | `engine/blocks/registry.json` (the 24 registered visual blocks) |
| `target_format` | e.g. `16x9_1080p`, `16x9_4k`, `9x16_reels`, `1x1_square` |

---

## Pacing & Editing Rules (Mandatory)
1. **Hook < 1.5–3.0 seconds (Scroll-Stopper)**: Beat 1 must deliver unmistakable visual motion from frame 0–45 (`PhysicsParticleField` converge, animated `LineGraph` / `Formula` emergence, 3D tumble, or bold `split` reveal) — never a static text card fading in.
2. **Big Visual Metaphors Over Text & Definition Boxes**: Never put dictionary definitions, explanatory sentences, or lots of small `14–20 px` text on screen—voiceover explains while a **large, centered visual centerpiece (`70–85%` of the assigned stage)** demonstrates the mechanism directly (`LineGraph`, `BarChart`, `AnatomicalOrgan3D`, `Camera3D` mesh, `Circle2D` / `Arrow` / particle physics), paired with at most 1 concise heading (`<= 4` words) and 1–2 bold anchors (`>= 24–32 px`).
3. **Snappy Text + Full-Ensemble Motion Across Longer Spans**: Keep `.write()` text reveals quick and normal (`0.35s–0.85s` — NEVER slow-motion multi-second letter trickles). When a beat/phrase runs `2.5s–6s`, animate the **entire ensemble** cleanly across `[start_s .. end_s]` (SDF box/heading entrance, keyword highlights, gauge/curve evolution, and progressive visual states).
4. **Open Loops Every 20–30 s**: For videos > 30 s, schedule a curiosity/chapter reset beat (`SectionMarker`, or mode pivot to `full_character` / `full_visual`) every 20–30 s.
5. **Cut ONLY at Phrase Boundaries / Silence Gaps**: Choose `anchor` words/phrases starting phrases or following `silence_gaps` in `narration_timeline.json`. Verify with `SceneTimeline.validate_pacing()` so zero transitions land mid-phrase, syncing ensemble triggers via `find_phrase_span()` / `schedule_on_phrase(..., lead_ms=50..100)`.
6. **Center Stage, Anchored Writing & Studio Typography, Box Padding & Exact Coordinates**: Plan compositions optically centered inside the unobstructed assigned screen (horizontally centered at `x = 540` including Y-axis overhang, vertically centered around `~605` in split or `~890–920` in full_visual on 9:16), using bold studio scale (`Oswald-Bold` `48–56 pt` headings, `>= 30–34 pt` graph axis labels, `>= 24–28 pt` ticks, zero unreadable `< 22 px` tags/loupe badges, `>= 28–36 px` box padding all around, `>= 48–60 px` title clearance, and exact `graph.coords_to_world()` anchors with zero irrelevant arrows). Settle backing cards before `Formula.write()` reveals start (never float/bob letters off their baseline, and never nest boxes inside boxes).
7. **Plan Motivated Studio Camera Moves & Enlarged Zooms (`Zoomed > Original`)**: Choreograph lateral pans, centered board push-ins, and `Camera3D` orbits (`all_of_maths` pattern) that **never push lower visuals into a fixed top heading**, keep zoom callouts larger (`1.25x–1.60x`) than source regions, use `render_sdf_card` gradient/glow craft, and fill `silence_gaps >= 0.35 s` with subtle drift + `enable_micro_motion()`.
8. **High-Budget Studio Director Blocking & Talking Presenter Rule (Videos & Shorts)**: Never leave static bare text, weak filler boxes, isolated symbols, or empty dark canvas holding for any length/frames (`>= 1.8–2.0s`) when genuine standalone visuals don't fit the span. Direct those beats using top-class studio blocking with the talking character: **(1) Centered Solo Anchor** (`full_character` / centered A-roll push-in) for pure storytelling/rhetorical beats, **(2) Centered Character + Flanking Side Animations/Text** (glassmorphic chips, Typst tokens, or mini-animations on **both left & right sides**, or beside one shoulder), or **(3) Left/Right Presenter + Side Animations/Text** on the opposite half of the screen, handing full stage smoothly back whenever genuine visual metaphors take over (`scene_3.py` standard). Never skip real diagrams where rich visuals belong, and avoid `< 1.8s` flash cuts.

---

## Step-by-Step Procedure

### Step 1 — Load Word Timestamps & Silence Gaps
```python
from engine.audio.narration_pipeline import NarrationTimeline
tl = NarrationTimeline.load("clients/<client>/videos/<slug>/audio/narration_timeline.json")
print("Duration:", tl.total_duration(), "Words:", len(tl.words), "Phrases:", len(tl.phrases))
for gap in tl.silence_gaps:
    print(f"Safe cut gap: {gap.start:.2f}s -> {gap.end:.2f}s ({gap.duration():.2f}s)")
```

### Step 2 — Segment Script into Beats
Map each phrase group in `tl.phrases` to one beat:
- Assign a short unique `id` (e.g. `hook`, `stat_latency`, `arch_flow`, `cta_outro`).
- Pick the **exact leading spoken phrase** as `anchor` (verify `tl.find_phrase_onset(anchor)` is not `None`).
- Choose a `block_category` (`narrative`, `technical`, `moat`) and candidate block from `engine/blocks/registry.json`:
  - Opening hooks -> `KineticHookTakeover`, `StatCounterReveal`, `SplitPresenterCard`
  - Stepwise workflows -> `ThreeStepCascade`, `ListBulletCascade`, `TimelineProgressBar`
  - Technical / code / data -> `CodeDiffWalkthrough`, `TerminalTypingScene`, `SystemArchDiagram`, `FormulaDerivationStage`, `AnimatedBarRace`, `AnimatedPieReveal`, `DataTableReveal`
  - Signature differentiators -> `PuppetPresenterBeat`, `VoxMapCallout`, `PhysicsDemo`, `UIZoomSpotlight`, `AnatomyLayerReveal`
  - Chapter resets -> `SectionMarker`, `QuoteCallout`
- Pick motivated inter-beat `transition`: `null` (hard cut for crisp pacing), `crossfade`, `whip_pan`, `zoom_cut`, `slide`, `dip_black`, or `glitch`. Reserve `whip_pan` / `zoom_cut` for energetic topic shifts, not every single cut.
- **Shorts & 16:9 Director Framing**: When targeting 9:16 Shorts, assign each beat `"layout_mode": "full_character" | "split" | "full_visual"` driven by the narration and feed beats into `ShortsStageComposer.add_segments_from_beats()`. For 16:9 documentary videos, act as a high-budget studio director: use full-stage diagrams for rich visualizations, and for any length/frames lacking genuine standalone visuals, specify whether the talking anchor stages **centered solo**, **centered with left/right flanking animations or text**, or positioned on the **left/right side alongside small animations/text** on the opposite side (`PuppetPresenterBeat` / `anchor_char` blocking).
- **Semantic Presenter Emotion, Arm/Hand Gesture & Stillness Mapping**: Whenever a human presenter (`PuppetCharacter`) is on screen, **analyze the narration first** (`tl.phrases` and `tl.silence_gaps`) before blocking/animating the character:
  - Derive each beat/clause's emotional shift from the narration's actual meaning and punctuation (e.g., confident explanation -> `HAPPY`/`NEUTRAL` warmth; rhetorical question / mystery / twist -> `THINKING`/`SURPRISED` curiosity; problem / friction -> `SAD`/`NEUTRAL` concern; insight / solution reveal -> bright `HAPPY`/`SURPRISED`), anchoring those expression transitions to exact `tl.find_phrase_onset(...)` timestamps.
  - Plan **arm/hand motion vs. purposeful stillness** directly from the narration cadence matching the `clients/gridnum/videos/all_of_maths/scenes/` benchmark: restrained hip/waist-level gestures (`el` within `±32°`, no excessive waving), open palms on questions, clean side-to-side alternation on contrasts, strokes landing *with* spoken stress rather than inside silent gaps, crisp motionless holds during conversational pauses (`< 1.25s`), and gentle rest settles on long breaks (`>= 1.25s`).

### Step 3 — Emit `<project_dir>/planning/beat_sheet.json`
Write `clients/<client>/videos/<slug>/planning/beat_sheet.json` (or `shorts/<slug>/planning/beat_sheet.json`):
```json
{
  "client": "gridnum",
  "title": "Gridnum Launch Explainer",
  "format": "16x9_1080p",
  "narration": "clients/gridnum/videos/demo/audio/narration_timeline.json",
  "beats": [
    {
      "id": "hook",
      "intent": "Arrest attention with core question",
      "block": "KineticHookTakeover",
      "anchor": "What if your",
      "lead_sec": 0.0,
      "emotion": "curious",
      "transition": "whip_pan",
      "notes": "Hero headline cascade synced to opening phrase"
    }
  ]
}
```
Verify every `anchor` resolves cleanly via `SceneTimeline.anchor()` before handing off to `04_visual_assembler`.
