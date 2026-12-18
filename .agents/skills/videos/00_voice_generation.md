# Skill: Voice Generation & Pronunciation Verification (`00_voice_generation` — Phase 0)

## Purpose
Check the client project workspace (`clients/<client>/videos/<slug>/` or `clients/<client>/shorts/<slug>/`) before ingesting audio. If raw narration audio already exists, proceed straight to **Phase 1 (`01_narration_ingest`)**. If instead there is only a narration script/text, author a **Gemini-native spoken narration script** (`narration.txt`) with natural-language style direction, inline vocal cues, and phonetic respellings (NOT legacy XML SSML), synthesize multi-take audio via [`scripts/generate_voice.py`](file:///scripts/generate_voice.py), audit every take with multimodal Gemini audio-listening QA (`gemini-3.8-flash`) + local Whisper ASR, and iterate with the user until cadence and pronunciation are confirmed.

---

## Trigger
Activate FIRST at the **start (Phase 0)** of every new video or Short before cleaning/aligning narration (`01_narration_ingest`), authoring beats (`03_beat_planner`), or writing scene code.

---

## Inputs & Discovery

Inspect `<project_dir>` (`clients/<client>/videos/<slug>/` or `clients/<client>/shorts/<slug>/`):
1. **Check for Existing Narration Audio:**
   - Look for `<project_dir>/narration.wav`, `narration.mp3`, `narration.m4a`, or `<project_dir>/audio/narration.*`.
   - If raw client audio is already present -> confirm path and **advance immediately to Phase 1 (`01_narration_ingest.md`)**.
2. **Check for Narration Script / Text & Client Voice Bible:**
   - If no audio file is present, locate the script (`<project_dir>/script.txt`, `<project_dir>/narration.txt`, `<project_dir>/planning/script.txt`, or the script supplied by the user).
   - Check `clients/<client>/_brand/voice.json` (or clone/customize from `clients/_template/_brand/voice.json`) for the client's locked `voice_name`, `language_code`, `style_prompts` (`short` vs `explainer`), `pronunciation_glossary`, and `target_wpm`.

---

## Step-by-Step Procedure (When Script-Only)

### Step 1 — Format-Aware AI Voice Direction (`<project_dir>/narration.txt`)
Before calling TTS, inspect **only the narration text**, the target format (`short` vs `explainer`), and `clients/<client>/_brand/voice.json`, and direct `<project_dir>/narration.txt` in clean Gemini-native prose (do **NOT** wrap in XML `<speak>`, `<break>`, `<say-as>`, or IPA `<phoneme>` tags):
- **YouTube Shorts (`short` — 9:16):**
  - Keep an entire Short (`<= 3800` chars) as a **single continuous block** so breath, pitch, and energy never reset mid-take.
  - Optimize for scroll-stopping retention: punchy hook delivery in sentence 1 (`155–190 WPM`), tight natural transitions, and sparse `<short pause>` only before a twist or punchline.
- **YouTube Explainers (`explainer` — 16:9):**
  - **Semantic Sub-Scene / Beat Splitting:** Break each `# SCENE` into logical sub-scenes (`# BEAT 1`, `# BEAT 2`, ...) at conceptual shifts in the narration (~200–550 chars per beat) so Gemini TTS maintains measured pacing (`128–152 WPM`) instead of accelerating across long unbroken walls of text.
  - **Per-Beat Tone Choreography (`# MOOD:` / `# STYLE:`):** Direct vocal contrast purely from the story arc of the narration using `# MOOD: hook|story|concept|emphasis|payoff|outro` (from `_brand/voice.json`'s `mood_prompts`) or custom `# STYLE: <cue>` lines:
    - *Opening Scene (Scene 1 — Hook & Momentum):* Lead with `# MOOD: hook` (`~150–165 WPM`, crisp intrigue, zero sluggishness) and tighter `# PAUSE: 0.45s–0.65s` tension gaps across the hook/problem beats, then soften into a warm launchpad line (`# PAUSE: 0.85s` at the scene handoff).
    - *Middle Scenes (Teaching & Discovery):* Use `story` → `concept` → `emphasis` → `payoff` (`~128–150 WPM`) with `# PAUSE: 0.85s–1.30s` cognitive breathing gaps after key rules, definitions, or conceptual pivots.
    - *Ending Scene (Resolution & Resonance):* Lift out of details with `payoff`, insert a deliberate `# PAUSE: 1.0s–1.2s` before the final thesis, and land on `# MOOD: outro` (`~120–132 WPM`, warm gravitas and clean finality).
  - **Cognitive Breathing Room (`# PAUSE: <sec>` + inline pauses):** Insert `# PAUSE: 0.9s`–`1.4s` between teaching beats where a dense concept needs time to sink in (stitched cleanly with pure digital silence and `12ms` cosine edge fades), plus sparse `<short pause>` / `<long pause>` inside heavy sentences.
- **Spoken Respellings (No IPA):** Write numbers, currency, symbols, and equations as spoken words (`$1.4M` -> `one point four million dollars`, `x²` -> `x squared`), and use `{{DisplayForm=>SpokenRespelling}}` (e.g. `{{Euler=>Oiler}}`) or `_brand/voice.json`'s `pronunciation_glossary` so Gemini speaks the right sound while `audio/transcript.txt` keeps canonical spelling for Phase 1 alignment. All `# BEAT`, `# MOOD:`, `# STYLE:`, and `# PAUSE:` lines are automatically stripped from the clean display transcript.

### Step 2 — Synthesize & Audition via `scripts/generate_voice.py`
Run [`scripts/generate_voice.py`](file:///scripts/generate_voice.py) (uses Vertex ADC via `google.genai` `gemini-3.8-flash-tts`, resamples via `soxr` to 48 kHz WAV, listens to every take with multimodal `gemini-3.8-flash` audio QA for pronunciation/tone/artifacts, and ranks takes via listening QA + WPM + gap/clip + local `faster_whisper` checks):
- **Single-scene / Shorts (`narration.txt` -> `narration.wav`):**
```bash
python scripts/generate_voice.py <project_dir>/narration.txt -o <project_dir>/narration.wav --takes 2 --write-transcript <project_dir>/audio/transcript.txt
```
- **Multi-Scene Videos — Strict Scene-by-Scene Sequential Flow:**
  For multi-scene videos (`# SCENE 1`, `# SCENE 2`, ... in `narration.txt`), synthesize and finalize **one scene at a time** using `--scene <N>`:
```bash
python scripts/generate_voice.py <project_dir>/narration.txt --scene 1 -o <project_dir>/audio/scene_1.wav --takes 2 --write-transcript <project_dir>/audio/scene_1_transcript.txt
```
  **MANDATORY SCENE-BY-SCENE GATE:** Do **NOT** generate audio for Scene `N+1` until the user has listened to and finalized Scene `N`!
- Use `--audit` to run Gemini audio-listening QA + Whisper ASR on an already-generated WAV without regenerating (`python scripts/generate_voice.py <project_dir>/narration.txt --scene 1 --audit`).
- Use `--dry-run` first to inspect resolved `_brand/voice.json` settings, spoken vs. display text, and chunk plan before synthesizing.
- Pass `--voice <Name>` / `--language <BCP-47>` / `--style "..."` / `--format short|explainer` when overriding `_brand/voice.json` defaults.
- *(If a legacy `.ssml` file is provided, `generate_voice.py` automatically strips XML tags and converts `<break>`/`<sub>` into Gemini-native inline pauses/respellings, printing a deprecation warning.)*

### Step 3 — Inspect Audio-Listening & ASR QA + MANDATORY Confirmation Gate (STOP HERE)
1. Review the printed **`Listen QA (gemini-3.8-flash)`** report (`verdict`, `pron=X/10`, `quality=Y/10`, `[CRITICAL]`, `[Pronunciation]`, `[Audio Quality]`, `[Pacing & Tone]`) alongside WPM, `max_internal_gap_s`, and Whisper ASR diffs. If Gemini listening QA flags a `FAIL` or clear mispronunciation/critical error, refine the `{{Display=>Spoken}}` respelling, punctuation, or mood cue and regenerate right away before asking the user to review.
2. Present `<project_dir>/narration.txt`, `<project_dir>/audio/transcript.txt` (or `scene_<N>_transcript.txt`), and `<project_dir>/narration.wav` (or `audio/scene_<N>.wav`, with listening QA & take metrics) to the user and **ASK THE USER TO LISTEN AND CONFIRM** final delivery and cadence.
3. **MANDATORY ITERATION LOOP:**
   - Do **NOT** advance to Phase 1 (or generate audio for the **next scene** in scene-by-scene mode) until the user confirms the current audio sounds studio-ready.
   - If any word, accent, pause, or tone sounds off, refine the punctuation, `<short pause>`/`<long pause>`, `{{Display=>Spoken}}` respelling, or `--style` direction in `narration.txt` / `_brand/voice.json` and re-run `scripts/generate_voice.py` for that scene only.

### Step 4 — Lock Raw Narration & Advance to Phase 1
Once the user confirms `<project_dir>/narration.wav` (or the finalized `audio/scene_<N>.wav` scene):
- Keep `<project_dir>/narration.txt` (and `_brand/voice.json`) alongside `<project_dir>/narration.wav` / `audio/scene_<N>.wav` for reproducibility.
- Proceed to **Phase 1 (`01_narration_ingest.md`)** for that finalized audio using `clean_preset="tts_studio"` (or `profile_client_audio(..., source_type="tts")`) so studio EQ, compression, `-16 LUFS` loudness, and Shorts/Explainer silence tightening are applied **without** spectral denoising or dereverb artifacts. In scene-by-scene mode, only start Phase 0 on Scene `N+1` after Scene `N` is finalized.
