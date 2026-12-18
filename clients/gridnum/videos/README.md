# Video Projects (`videos/`)

Create one self-contained subdirectory per long-form 16:9 video:

```text
videos/<video_slug>/
├── audio/      # Phase 0, 1, 5 & 6: narration.ssml, raw/clean .wav, music/, narration_timeline.json, audio_master.aac
├── planning/   # Phase 0, 3–6: script.txt, beat_sheet.json, video_spec.yaml, sfx_spec.json, sound_spec.json
├── cues/       # Phase 4: cues.json, cues.edl
├── assets/     # Custom SVGs, reference storyboards, diagrams
├── scenes/     # Phase 4: scene_1.py, scene_2.py, _common.py
├── project.py  # Master multi-scene VideoProject -> renders/
└── renders/    # Phase 4–7: draft.mp4, sfx_preview.mp4, master.mp4, qa_report.json
```

Clone `_sample_video/` as your starting point for any new video.
