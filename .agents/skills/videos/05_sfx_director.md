# Skill: SFX Director (`05_sfx_director` — Phase 5)

## Purpose
Spot, trim, level-normalize, and audition **ONLY Sound Effects + Cleaned Narration** (with **zero background music**) so every transition, UI pop, curve pin, scanner hum, and spark burst is crisp, frame-accurate, and approved by the user BEFORE any music bed is layered in Phase 6.

---

## Trigger
Activate during **Phase 5**, after Phase 1 (`narration_clean.wav`, `narration_timeline.json`) and Phase 4 (`renders/draft.mp4`, `cues/cues.json`), when SFX design is requested. Always complete & finalize SFX here before running **Phase 6 (`06_music_director`)**.

---

## Inputs Required
| Field | Description |
|---|---|
| `beat_sheet` | Path to `<project_dir>/planning/beat_sheet.json` (or `planning/video_spec.yaml`) |
| `cues_json` | Path to `<project_dir>/cues/cues.json` |
| `narration_wav` | Path to `<project_dir>/audio/narration_clean.wav` |
| `narration_timeline` | Path to `<project_dir>/audio/narration_timeline.json` |
| `video_path` | Rendered video (`renders/draft.mp4` for audition, or full-res `renders/visual_only.mp4`) |

---

## Curated Studio Foley & SFX Catalog (`sound_effects/catalog.json`)
`SFXCueSelector` & `select_sfx_for_project()` select realistic studio clips (`style_tier="realistic_studio"`, excluding retro 8-bit game bleeps/comedic clips unless requested) from `sound_effects/` (9 organized suites with `peak_onset_s` transient centers, onset trims, and RMS loudness offsets). Every clip is **sliced strictly to the animation's exact duration** (`duration_frames / fps` around `peak_onset_s`) with smooth raised-cosine fade-in/out tails, collision spacing (`>= 180 ms`), spatial panning, and JUCE `pedalboard` SFX mastering (sub HPF, `11.8 kHz` warm air roll-off, `2.5 kHz` vocal-pocket dip, and subtle studio room glue) before auditioning.

| Cue Key | Use Case | Forbidden |
|---|---|---|
| `card_pop` | Card reveals, staggered list items, SDF badges & pills | Laser zaps |
| `ui_click` | Formula highlights, typing, switches | Sci-fi chirps |
| `whoosh_soft` | Active `whip_pan` / `slide` transitions only (rate-limited) | Firing on consecutive hard cuts |
| `logo_land` | Opening kinetic hook, `zoom_cut` impact | Cartoon plops |
| `counter_tick` | Curve Peak/Dip pins, chart ticks, `StatCounterReveal` | Coin jingles |
| `data_reveal` | LineGraphs, BarCharts, formulas locking in | Alien beeps |
| `hologram_scan` | 3D anatomy scans, magnifying loupe, telemetry | Loud alarms |
| `sparkle` | Closed-form particle bursts, insight highlights | Long shrill bells |

---

## Step-by-Step Procedure

### Step 1 — Auto-Spot & Trim SFX Cues (`select_sfx_for_project`)
```python
from engine.audio import SoundDirector, SoundSpec, select_sfx_for_project

cues = select_sfx_for_project(
    cues_path="clients/<client>/shorts/<slug>/cues/cues.json",
    beat_sheet_path="clients/<client>/shorts/<slug>/planning/beat_sheet.json",
)
```
Review each event's `cue`, chosen WAV (`variant_path`), `clip_start_s`, `duration_s` cap (preventing punctuation SFX from ringing across later phrases), `pan`, and `gain_db`.

### Step 2 — Save `<project_dir>/planning/sfx_spec.json` (`Music = None`)
```python
sfx_spec = SoundSpec(
    narration_wav="clients/<client>/shorts/<slug>/audio/narration_clean.wav",
    narration_timeline="clients/<client>/shorts/<slug>/audio/narration_timeline.json",
    music_path=None,   # Strictly deferred to Phase 6 (`06_music_director`)
    music_mood=None,
    sfx_events=cues,
    master_glue=True,
)
sfx_spec.save("clients/<client>/shorts/<slug>/planning/sfx_spec.json")
```

### Step 3 — Mix Narration + SFX Only (`sfx_preview.mp4`)
```python
director = SoundDirector()
aac_path, sfx_mp4, report = director.mix(
    spec=sfx_spec,
    output_dir="clients/<client>/shorts/<slug>/audio",
    video_path="clients/<client>/shorts/<slug>/renders/draft.mp4",
    muxed_video_path="clients/<client>/shorts/<slug>/renders/sfx_preview.mp4",
)
```
*(Preserve or rename `audio/audio_sfx_preview.aac` cleanly if keeping separate stems from Phase 6's `audio_master.aac`.)*

### Step 4 — MANDATORY SFX Audition & Confirmation Gate (STOP HERE)
Present `<project_dir>/renders/sfx_preview.mp4` and the exact cue table (timestamp, visual event, SFX file, gain) to the user and **STOP**.
Ask the user to listen cleanly **without music** and confirm:
- Do all SFX match their on-screen visuals?
- Are timing offsets, durations, and volumes balanced behind the voice?
Modify `sfx_spec.json` / swap WAV choices and regenerate `sfx_preview.mp4` until SFX are explicitly approved before starting **Phase 6 (`06_music_director`)**.
