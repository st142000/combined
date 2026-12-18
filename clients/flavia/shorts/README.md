# Mobile Vertical Shorts (`shorts/`)

Create one self-contained subdirectory per 9:16 vertical Short:

```text
shorts/<short_slug>/
├── audio/      # Phase 0, 1, 5 & 6: narration.ssml, raw/clean .wav, narration_timeline.json, audio_master.aac
├── planning/   # Phase 0, 3–6: script.txt, beat_sheet.json, video_spec.yaml, sfx_spec.json, sound_spec.json
├── cues/       # Phase 4: cues.json, cues.edl
├── short_1.py  # Phase 4: 9:16 GameScene script (`/shorts/` triggers auto 720x1280 draft & 2160x3840 master!)
└── renders/    # Phase 4–7: draft.mp4, sfx_preview.mp4, master.mp4, qa_report.json
```

Clone `_sample_short/` as your starting point for any new vertical Short.
