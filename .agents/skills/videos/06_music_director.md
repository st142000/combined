# Skill: Music Director & Broadcast Mastering (`06_music_director` — Phase 6)

## Purpose
Once Narration (Phase 1) and SFX (Phase 5) are approved, score the video with a voice-safe real instrumental bed from `background_music/catalog.json` (or a client track), configure frame-accurate speech auto-ducking + gap bloom + `2.6 kHz` vocal-pocket EQ, run two-pass `-14 LUFS / -1.5 dBTP` mastering into `audio_master.aac`, and mux the final broadcast MP4 (`renders/master.mp4`).

---

## Trigger
Activate during **Phase 6**, **after Phase 5 (`05_sfx_director`) SFX have been auditioned and finalized** (or directly after Phase 4 if music-only without SFX was requested).

---

## Inputs Required
| Field | Description |
|---|---|
| `beat_sheet` | Path to `<project_dir>/planning/beat_sheet.json` (or `planning/video_spec.yaml`) |
| `sfx_spec` | Approved `<project_dir>/planning/sfx_spec.json` (`sfx_events` locked in Phase 5, optional if music-only) |
| `narration_wav` | Path to `<project_dir>/audio/narration_clean.wav` |
| `narration_timeline` | Path to `<project_dir>/audio/narration_timeline.json` |
| `video_path` | Full-resolution visual render (`renders/visual_only.mp4` from `--fhd` / `--master`) |
| `music_path` / `mood_hint` | Curated track path (`background_music/.../*.wav`) or editorial query |

---

## Studio Music Selection Policy
- **NEVER rely on synthetic raw sine beds** for client deliverables. Resolve a real 48 kHz instrumental track from `background_music/catalog.json` (8 mood suites) via **`select_music_for_project()`** / **`resolve_music_from_catalog()`**.
- Prioritize tracks with **`has_vocals=False`** and **`voice_safe=True`** (`1–4 kHz` voice-band energy `<= 0.12`) so instrumentation supports emotion without masking dialogue.
- Loop seamlessly with `music_loop_crossfade_s=0.6` and apply smooth `music_fade_in_s` / `music_fade_out_s`.

---

## Step-by-Step Procedure

### Step 1 — Score & Rank Matching Music Tracks (`select_music_for_project`)
```python
from engine.audio import SoundDirector, SoundSpec, select_music_for_project

music_pick = select_music_for_project(
    beat_sheet_path="clients/<client>/shorts/<slug>/planning/beat_sheet.json",
    mood_hint="curious psychology neuroscience",  # optional steering mood/tags
    top_k=3,
)
print("Top candidates:", [(t["id"], t["suite"], t["bpm"], t["voice_band_ratio_1_4khz"]) for t in music_pick["candidates"]])
chosen_track = music_pick["music_path"]
```

### Step 2 — Merge Approved Phase 5 SFX + Music into `<project_dir>/planning/sound_spec.json`
```python
from pathlib import Path

sfx_spec_path = Path("clients/<client>/shorts/<slug>/planning/sfx_spec.json")
if sfx_spec_path.exists():
    sfx_spec = SoundSpec.load(sfx_spec_path)
    nar_wav, nar_tl, sfx_events = sfx_spec.narration_wav, sfx_spec.narration_timeline, sfx_spec.sfx_events
else:
    # Music-only path when Phase 5 SFX was skipped
    nar_wav = "clients/<client>/shorts/<slug>/audio/narration_clean.wav"
    nar_tl = "clients/<client>/shorts/<slug>/audio/narration_timeline.json"
    sfx_events = []

sound_spec = SoundSpec(
    narration_wav=nar_wav,
    narration_timeline=nar_tl,
    music_path=chosen_track,
    music_mood=None,
    music_start_s=0.0,
    music_offset_s=0.0,
    music_fade_in_s=0.6,
    music_fade_out_s=1.4,
    music_loop_crossfade_s=0.6,
    sfx_events=sfx_events,           # Preserves approved Phase 5 SFX (or [] if music-only)
    speech_duck_db=-12.0,            # -10 to -14 dB under speech
    gap_bloom_db=-6.0,               # Swells cleanly in pauses > 0.6s
    duck_release_s=0.40,
    eq_duck_db=-3.5,                 # 2.6 kHz vocal-pocket cut
    master_glue=True,
)
sound_spec.save("clients/<client>/shorts/<slug>/planning/sound_spec.json")
```

### Step 3 — Run `SoundDirector.mix()` on Full-Res Visuals & Verify Loudness
Ensure `renders/visual_only.mp4` is the full-resolution `--fhd` or `--master` render (not the 720p `--draft`), then mix `audio_master.aac` onto it -> `renders/master.mp4`:
```python
director = SoundDirector()
aac_path, final_mp4, report = director.mix(
    spec=sound_spec,
    output_dir="clients/<client>/shorts/<slug>/audio",
    video_path="clients/<client>/shorts/<slug>/renders/visual_only.mp4",
    muxed_video_path="clients/<client>/shorts/<slug>/renders/master.mp4",
)
assert report.passes_broadcast_spec, f"Loudness check failed: {report}"
```
Confirm outputs:
- `<project_dir>/audio/audio_master.aac`
- `<project_dir>/audio/loudness_report.json` (`passes_broadcast_spec: true`, `-14.0 LUFS`, `<= -1.5 dBTP`)
- `<project_dir>/renders/master.mp4`

### Step 4 — Confirm Music Balance & Advance to Phase 7 (`07_qa_reviewer`)
Ask the user to listen to `renders/master.mp4` (optionally auditioning the top 2–3 `music_pick["candidates"]` or adjusting `speech_duck_db` / `base_music_db`) before running **Phase 7 (`07_qa_reviewer`)**.
