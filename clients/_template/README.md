# Client Project Starter Template

Turnkey template for multi-deliverable studio production. Each deliverable format has its own top-level folder, and each individual video, short, or picture lives in its own **self-contained project subdirectory** containing every Phase 0–7 input and generated artifact.

## Directory Structure

```text
clients/[client_name]/
├── _brand/                           # Shared Brand Kit (`palette.py`, `characters.py`, `logos/`)
│
├── videos/                           # 1. Long-Form 16:9 Video Projects
│   └── <video_slug>/                 #    Self-contained per-video folder (clone `_sample_video/`)
│       ├── audio/                    #    Client voiceovers (.mp3/.wav), `narration_timeline.json`, `audio_master.aac`
│       ├── planning/                 #    `script.txt`, `beat_sheet.json`, `video_spec.yaml`, `sound_spec.json`
│       ├── cues/                     #    `cues.json`, `cues.edl`
│       ├── assets/                   #    Diagrams, SVGs, storyboards
│       ├── scenes/                   #    `scene_1.py`, `scene_2.py`, `_common.py`
│       ├── project.py                #    Master multi-scene VideoProject -> `renders/`
│       └── renders/                  #    `draft.mp4`, `master.mp4`, `qa_report.json` (.gitignored)
│
├── shorts/                           # 2. Mobile 9:16 Vertical Shorts (path `/shorts/` auto-enables 9:16)
│   └── <short_slug>/                 #    Self-contained per-short folder (clone `_sample_short/`)
│       ├── audio/                    #    Voiceover (.mp3/.wav), `narration_timeline.json`, `audio_master.aac`
│       ├── planning/                 #    `script.txt`, `beat_sheet.json`, `video_spec.yaml`, `sound_spec.json`
│       ├── cues/                     #    `cues.json`, `cues.edl`
│       ├── short_1.py                #    Main 9:16 GameScene script
│       └── renders/                  #    `draft.mp4`, `master.mp4`, `qa_report.json` (.gitignored)
│
├── pictures/                         # 3. Still Pictures, Thumbnails & Banners
│   └── <picture_slug>/               #    Clone `_sample_picture/`
│       ├── create_thumbnail.py       #    YouTube thumbnail / graphic script
│       ├── create_banner.py          #    Social channel banner script
│       └── renders/                  #    Final PNG / WebP / SVG exports (.gitignored)
│
├── presentations/                    # 4. Presentation Decks (`.pptx` & 16:9 `.pdf`)
│   └── create_deck.py
│
├── documents/                        # 5. Technical Documents & Social Carousels (`.pdf`)
│   ├── create_report.py
│   └── create_carousel.py
│
└── lottie/                           # 6. Vector Micro-Animations (`.json`, `.lottie`)
    └── create_micro_animation.py
```

## Quick Start for a New Client or Project

```bash
# 1. Initialize a new client workspace:
cp -r clients/_template clients/my_new_client

# 2. Start a new video or Short by cloning its sample folder:
cp -r clients/my_new_client/videos/_sample_video clients/my_new_client/videos/my_explainer
cp -r clients/my_new_client/shorts/_sample_short clients/my_new_client/shorts/hook_1

# 3. Profile, Draft, & Master Render:
python clients/my_new_client/shorts/hook_1/short_1.py --profile-sample 24
python clients/my_new_client/shorts/hook_1/short_1.py --draft -o clients/my_new_client/shorts/hook_1/renders/draft.mp4
python clients/my_new_client/shorts/hook_1/short_1.py --master -w auto -o clients/my_new_client/shorts/hook_1/renders/master.mp4
```
