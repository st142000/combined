# Skill: Narration Ingest & Alignment (`01_narration_ingest` — Phase 1)

## Purpose
Clean and normalize approved raw narration audio (from Phase 0 — either client-supplied recording or confirmed Gemini-TTS audio), tighten silences non-destructively, and produce `narration_timeline.json` (word timestamps, phrase boundaries, and silence gaps), `transcript.txt`, and `SpeechSyncTrack` / `AudioAnalyzer` tracks.

---

## Trigger
Activate during **Phase 1**, immediately after **Phase 0 (`00_voice_generation`)** confirms raw narration audio is present and approved (`<project_dir>/narration.wav` / `.mp3`), and before brand ingest (`02_brand_ingest`), beat planning (`03_beat_planner`), or scene authoring.

---

## Path A — Raw Audio Ingest, Cleaning & Alignment (Standard Phase 1 Flow)
When raw narration audio exists from Phase 0 (client recording or approved `scripts/generate_voice.py` render in `<project_dir>/narration.wav`), calibrate & store their per-client channel strip once inside `clients/<client>/_brand/audio_profile.json` (`profile_client_audio`) and let Phase 1 auto-load it (`clean_preset="auto"`, `silence_preset="auto"`):

> **Important for Phase 0 Gemini TTS (`narration.wav`):** Synthetic Gemini TTS is already noise-free and anechoic. Pass `source_type="tts"` to `profile_client_audio(...)` (or `clean_preset="tts_studio"` to `ingest_client_narration(...)`) so Phase 1 bypasses `noisereduce`/WPE dereverb and applies only clean broadcast vocal finishing (sub-rumble HPF, subtle warmth/presence EQ, gentle de-esser, `1.65:1` leveling, transparent `-50 dB` pause downward gate without touching speech, `-16 LUFS` two-pass loudnorm, zero injected noise floor, and format-aware silence tightening: `"shorts"` tightens aggressively to `0.17s–0.25s`, while `"explainer"` preserves intentional `<= 1.25s` cognitive pauses and `"explainer_preserve"` keeps pauses up to `3.0s`).

1. **First take for a client (calibrate & save `_brand/audio_profile.json`):**
   ```python
   from engine.audio import profile_client_audio

   prof = profile_client_audio(
       "clients/<client>/videos/<slug>/narration.wav",
       client_name="<client>",
       silence_mode="shorts",    # "explainer" (16:9) | "shorts" (9:16)
       remove_fillers=True,
       source_type="tts",        # Use "tts" explicitly for Phase 0 Gemini TTS (even with breaths); use "auto" for recorded human audio
       save_path="clients/<client>/_brand/audio_profile.json",
   )
   print(prof.notes)
   ```
   Review/tune `clean` (`EQ`, `vocal_rider_db`, `dynamic_debox_db`, `harmonic_warmth`, `harmonic_air`, `studio_air_floor_db`) & `silence` parameters in `clients/<client>/_brand/audio_profile.json` alongside `_brand/palette.py`.

2. **Clean, tighten silences, & align (`auto` loads `clients/<client>/_brand/audio_profile.json` and checks raw-take drift against `baseline`):**
   ```python
   from engine.audio import ingest_client_narration

   clean_wav, tl, clean_report = ingest_client_narration(
       audio_path="clients/<client>/videos/<slug>/narration.wav",
       output_dir="clients/<client>/videos/<slug>/audio",
       transcript=transcript,
       # Optional explicit override for Gemini TTS when no _brand/audio_profile.json exists yet:
       # clean_preset="tts_studio",
   )
   print(
       clean_report.denoise_backend, clean_report.dsp_backend,
       f"{clean_report.input_duration_s:.2f}s -> {clean_report.duration_s:.2f}s",
       f"(profile={clean_report.profile_path or 'default'}, warnings={len(clean_report.drift_warnings)})",
   )
   ```
   *(You can still override per call with `clean_preset="tts_studio"|"crisp"|"light"|"heavy_room"`, `silence_preset="shorts"|"explainer"|"off"`, or standalone `clean_narration_audio` / `tighten_narration_audio`. Trimmed spans log to `<project_dir>/audio/silence_cuts.json`.)*
3. For talking-presenter Shorts/videos, bind `SpeechSyncTrack` (`engine/audio/speech_sync.py`) and `AudioAnalyzer(str(clean_wav), fps=FPS)` to `narration_clean.wav` for clean lip sync and expressions (do NOT draw visible waveform strips, audio rings, or captions unless explicitly requested).
   - **Mandatory Rhubarb `.lipsync.json` Freshness & Phonetic Multilingual Check**: Always run/refresh `rhubarb -r phonetic` for non-ASCII / Hindi / Hinglish tracks (`dialog_text` non-ASCII automatically selects `phonetic` in `engine/audio/narration_pipeline.py`), and verify `abs(lipsync.metadata.duration - clean_wav_duration) <= 0.25s` and active-speech closed `'X'` rate `< 1%` across every scene (`scene_<N>_clean.lipsync.json` must ALWAYS be regenerated after any re-cut, silence trim, or re-clean of `scene_<N>_clean.wav`). Also confirm `_classify_clause_expression()` shows non-trivial expression shifts (`PROBLEM`/`QUESTION`/`REVEAL`, not 100% static neutral) on the script's language/keywords.
4. **Scene-by-Scene Multi-Scene Mode (`audio/scene_<N>.wav` -> `scene_<N>_clean.wav` & `scene_<N>_timeline.json`):**
   - When Phase 0 runs **scene-by-scene** on a multi-scene video, calibrate `clients/<client>/_brand/audio_profile.json` once from the finalized Scene 1 WAV (`profile_client_audio(..., source_type="tts")`), then clean & align each confirmed `audio/scene_<N>.wav` individually (`clean_narration_audio` + alignment -> `audio/scene_<N>_clean.wav` & `audio/scene_<N>_timeline.json`) before moving to Phase 0 of Scene `N+1`.
   - Spot-check `scene_<N>_timeline.json` / `narration_timeline.json` word timestamps against actual speech (`faster_whisper` `word_timestamps=True` on `<project_dir>/audio/*_clean.wav`) before Phase 3/4 beat anchoring whenever Hindi/English mixed scripts or long segments risk aligner drift, so visuals never slip ahead of or behind the real voiceover.
   - Do **NOT** synthesize or ingest Scene `N+1` until Scene `N` is finalized by the user. Once all scenes are finalized, their `scene_<N>_clean.wav` files can be stitched sequentially into `audio/narration_clean.wav` for full-video `VideoProject` / Phase 5–6 `SoundDirector.mix()`.

---

## Path B — Legacy Fallback (Engine TTS Synthesis Only When Phase 0 `scripts/` Voice Generator Is Unavailable)
## Inputs Required
| Field | Description |
|---|---|
| `script` | The full narration script text (plain prose, no SSML) |
| `client_name` | Slug matching `clients/<client_name>/` (e.g. `gridnum`) |
| `project_name` | Output subdirectory slug (e.g. `q1_launch`) |
| `voice` | TTS voice name or ID (default: `"Rachel"` for ElevenLabs) |
| `tts_provider` | `"elevenlabs"` (default), `"kokoro"`, or `"piper"` |

---

## Step-by-Step Procedure

### Step 1 — Determine TTS Provider
- Check if `ELEVENLABS_API_KEY` is set in the environment.
  - If yes → use `ElevenLabsTTS`.
  - If no → check if `kokoro` package is installed → use `KokoroTTS(lang="a")`.
  - If neither → use `PiperTTS`. Warn the user that a Piper voice model path
    is required via `PIPER_MODEL` env var.

### Step 2 — Set Project-Local Output Directory
```python
# Store narration alongside the video or Short (`videos/<slug>/audio` or `shorts/<slug>/audio`):
output_dir = f"clients/{client_name}/videos/{project_name}/audio"
```

### Step 3 — Run the Pipeline
```python
from engine.audio.narration_pipeline import (
    NarrationPipeline, ElevenLabsTTS, KokoroTTS, PiperTTS
)

# Pick provider (Step 1 logic above)
tts = ElevenLabsTTS()  # or KokoroTTS() / PiperTTS()

pipeline = NarrationPipeline(
    tts=tts,
    output_dir=output_dir,
    min_silence_gap_s=0.4,   # gaps >= 400ms are safe cut points
    max_phrase_gap_s=0.35,   # phrase boundaries (never cut inside)
    run_rhubarb=True,        # use Rhubarb if on PATH, else heuristic visemes
)

timeline = pipeline.run(
    script=script,
    voice_id=voice,
    force=False,             # set True to re-synthesize even if cached
)
```

### Step 4 — Confirm Outputs
Verify these two files now exist inside `<project_dir>/audio/`:
- `<project_dir>/audio/narration.wav` (or client `.mp3`/`.wav`) — the narration audio
- `<project_dir>/audio/narration_timeline.json` — word/phrase timestamps + silence gaps

Print a confirmation summary:
```
✓ Narration: 42.3 seconds, 187 words, 23 phrases, 11 silence gaps
✓ Provider: elevenlabs / Rachel
✓ Rhubarb: visemes merged (or: heuristic visemes applied)
✓ Files: clients/gridnum/videos/q1_launch/audio/narration.wav
         clients/gridnum/videos/q1_launch/audio/narration_timeline.json
```

### Step 5 — Spot-Check & Mandatory User Verification Gate (STOP HERE)
1. Save the plain-text transcript alongside the cleaned audio at `<project_dir>/audio/transcript.txt`.
2. Sample 5 words from `timeline.words` and confirm non-zero timestamps (`confidence > 0.0` when WhisperX aligned; warn if fallback was used).
3. **MANDATORY STOP GATE:** Present `<project_dir>/audio/narration_clean.wav`, the cleanup & silence-trim metrics (`input_duration_s` -> `duration_s`, `silence_removed_s`, `input_rms_db` -> `output_rms_db`, peak, denoise backend, `silence_cuts.json`), and `<project_dir>/audio/transcript.txt` (plus phrase timestamps) to the user and **STOP**.
4. Ask the user to listen to `narration_clean.wav` and confirm/edit `transcript.txt` before moving on. Only if the user modifies `transcript.txt` should you re-align `narration_timeline.json`; wait for the user to confirm before starting Phase 2 / Phase 3!

---

## SceneTimeline Narration Anchoring Reference
After Phase 1 runs, load `narration_timeline.json` in scene `setup()` and use **phrase-locked anchors** rather than hardcoded frame integers (preserving exact sync across 30fps `--draft` and 60fps `--master`):

```python
# IN SCENE setup():
self.timeline.load_narration(os.path.join(PROJECT_DIR, "audio", "narration_timeline.json"))

# Phrase-locked reveals (defaults to 70ms anticipation lead so visual lands as word begins):
self.timeline.schedule_on_phrase("Welcome", duration=2.0, name="hook_card", lead_ms=70)
start_f, end_f = self.timeline.anchor_phrase_span("Start your trial")
T_STAT = self.timeline.anchor("142,000", lead_sec=0.07)
T_CTA_END = self.timeline.anchor_end("trial")
GAPS = self.timeline.silence_gaps(min_gap_sec=0.35)   # safe cut & dead-air micro-motion windows
TOTAL_FRAMES = self.timeline.narration_duration_frames()
```

**Rules:**
- NEVER write `T_X = int(2.5 * self.fps)`. Use `schedule_on_phrase()` / `anchor_phrase_span()` / `anchor()`.
- ALWAYS call `load_narration()` in `setup()` before scheduling phrase anchors.
- If a word or phrase isn't found cleanly, adjust spelling or supply `fallback_frame=N`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ELEVENLABS_API_KEY` missing | Set env var or switch to `KokoroTTS` |
| `whisperx` not installed | `pip install whisperx` |
| All `confidence == 0.0` | Alignment failed; check whisperx install |
| `anchor()` raises `LookupError` | The word isn't in the script. Check spelling or use `fallback_frame=` |
| Rhubarb not found | Install from https://github.com/DanielSWolf/rhubarb-lip-sync/releases |
| WAV silent / zero bytes | TTS API error; check API key and quota |
