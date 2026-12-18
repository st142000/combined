# Skill: Automated QA Reviewer & Master Export (`07_qa_reviewer` — Phase 7)

## Purpose
Run pacing checks (`SceneTimeline.validate_pacing()`), preflight profiling (`--profile-sample`), the 4-stage automated QA Gate (`engine.agents.qa_gate`), final production/master export (`--fhd` or `--master -w auto --benchmark`), and `scratch/` cleanup before client delivery.

---

## Trigger
Activate during **Phase 7**, after visual assembly (Phase 4), SFX locking (Phase 5), and music mixing (Phase 6), BEFORE final client delivery.

---

## The 4 QA Stages

| Stage | Target | Failure Conditions |
|---|---|---|
| **1. AST Linter** | Scene/block `.py` files | `int(size * sc)` fonts, `self.layout.rect(...) * sc`, `self.x +=` inside `draw()`, unseeded `random.*`, hardcoded hex outside `palette.py`, foreign engines (`pygame`/`manim`/`hyperframes`), `disabled_3d_character` (`use_gl=False` / `enable_3d_body=False` / `enable_25d=False` on `PuppetCharacter`/`CharacterConfig`), talking rigs missing dynamic `set_continuous_expression()` *(warning)* |
| **2. 480p Motion & Contrast Probe** | Spec palette + 480p MP4 | Any >= 1.5 s span with `< 0.5%` changing pixels, WCAG AA text contrast `< 4.5:1`, or `> 95%` black frames within ±5 frames of non-dip cuts |
| **3. Contact Sheet Vision Review** | `qa_contact_sheet.png` | Fails 60-30-10 balance, 375 px mobile legibility, mouth/text overlap (< 2.5 s) or unrequested chrome (labels/captions/timestamps/waveforms), weak frame 0 hook, or unmotivated transitions |
| **4. Audio & Multimodal A/V Sync Verification** | Final MP4 (when audio requested) | Missing audio stream, loudness outside `-14.0 ± 0.5 LUFS`, TP > `-1.5 dBTP`, silent track, container A/V drift > `40 ms`, or semantic cue-to-speech A/V desync (> `0.5 s` early pop, premature fade-out, or lip-sync drift in `gemini-3.8-flash` MP4 watch-and-listen check) |

---

## Step-by-Step Procedure

### Step 1 — Run QA Gate (Block Spec OR Custom `GameScene` / Shorts)
- **Path A — Declarative `video_spec.yaml` (with Auto-Repair):**
```python
from engine.agents import QAGate

gate = QAGate(max_repair_loops=3)
repaired_spec, report, repairs = gate.run_with_autorepair(
    spec="clients/<client>/videos/<slug>/planning/video_spec.yaml",
    output_path="clients/<client>/videos/<slug>/renders/master.mp4",
    work_dir="scratch/qa_gate",
    probe_480p=True,
    require_audio=True,  # set False only for silent visual-only specs
)
print(report.format_summary())
```
- **Path B — Custom `GameScene` / 9:16 Shorts (`short_1.py` / `scenes/`):**
```python
from engine.agents import QAGate

gate = QAGate()
report = gate.run(
    video_path="clients/<client>/shorts/<slug>/renders/master.mp4",
    scene_paths=["clients/<client>/shorts/<slug>/short_1.py"],
    work_dir="scratch/qa_gate",
    require_audio=True,  # set False only for intentionally silent renders
)
print(report.format_summary())
```
Or from CLI:
```bash
python -m engine.agents.qa_gate --video <project_dir>/renders/master.mp4 --lint-dir <project_dir>/short_1.py --require-audio --report-out <project_dir>/renders/qa_report.json
```

### Step 2 — Inspect Contact Sheet Vision Review
Read `report.contact_sheet_path` and verify all vision rubric checks from `report.vision_rubric_prompt`:
1. 60-30-10 spatial color balance
2. Sharp text at simulated `375 px` mobile width
3. Conceptual typography clarity (`Inter`/`Oswald` + SDF cards)
4. Zero mouth vs. heading/diagram overlap in opening `2.5 s` (and verify no unrequested client labels, captions, timestamp progress bars, or sound animations appear)
5. Talking characters keep camera eye contact while brows, eyelids, and additive mouth corners morph dynamically with narration meaning across `SpeechSyncTrack.sample_expression()` + calm hip-level presenter poise, AND `.lipsync.json` is verified fresh against clean `.wav` (`abs(lipsync_dur - wav_dur) <= 0.25s`, using `rhubarb -r phonetic` for non-ASCII/Hinglish so speech-closed `'X'` bins `< 1%`).
6. Visually arresting opening frame (`f = 0`)
7. Motivated transitions
8. When narration audio exists, run or confirm the multimodal `gemini-3.8-flash` (`video/mp4`) side-by-side watch-and-listen sync check so every reveal, hold, and lip-sync tracks the spoken voiceover cleanly without early pops or premature fades.

### Step 3 — Interpret & Repair Remaining Issues (Max 3 Loops)
- If `contrast_low` occurred, verify `repaired_spec["palette_overrides"]` meets WCAG AA (`>= 4.5:1`).
- If `static_slideshow_window` occurred, inspect the reported timestamps (`s_sec..e_sec`), split the beat into kinetic sub-beats (e.g. `ThreeStepCascade`, `ListBulletCascade`, `CodeDiffWalkthrough`) or trim duration.
- If `audio_loudness_out_of_spec` occurred, re-run `06_music_director` (`SoundDirector.mix()`).
- If `attempt == 3` and `report.passed == False`, stop auto-repair and surface `report.format_summary()` + `contact_sheet.png` directly to the user.

### Step 4 — Verify Master Output & Cleanup
- If `renders/master.mp4` already passed Phase 6 `SoundDirector.mix()` on the full-resolution `--fhd` / `--master` visual render (`renders/visual_only.mp4`), do **NOT** overwrite it by re-running `python my_scene.py --master` without re-muxing audio!
- If any Phase 7 fix required re-rendering `GameScene` visuals at full resolution, render to `renders/visual_only.mp4` (`--fhd` or `--master -w auto --benchmark`) and immediately re-run `SoundDirector.mix()` with `planning/sound_spec.json` -> `renders/master.mp4` (and re-verify `QAGate` passes).
- Confirm `[Benchmark]` `p95` and `max` latency are healthy (`quadratic_warning == False`), then delete temporary `scratch/qa_gate/` frames and probe renders after final master delivery is confirmed.
