# Flávia Ceccato — Studio Client Workspace

Turnkey multi-deliverable studio workspace following `clients/_template/`. Each deliverable format has its own dedicated top-level folder (`videos/`, `shorts/`, `pictures/`, `presentations/`, `documents/`, `lottie/`), and each individual video, short, or picture lives inside its own self-contained project subdirectory.

## Directory Structure

```text
clients/flavia/
├── _brand/                           # Shared Brand Kit (`palette.py`, `characters.py`, `backgrounds.py`, `audio_profile.json`, `logos/`)
│
├── videos/                           # 1. Long-Form 16:9 Video Projects
│   └── <video_slug>/                 #    e.g. `video_1/` (`audio/`, `planning/`, `cues/`, `assets/`, `scenes/`, `project.py`, `renders/`)
│
├── shorts/                           # 2. Mobile 9:16 Vertical Shorts (path `/shorts/` auto-enables 9:16)
│   └── <short_slug>/                 #    e.g. `short_1/` (`audio/`, `planning/`, `cues/`, `short_1.py`, `renders/`)
│
├── pictures/                         # 3. Still Pictures, Thumbnails & Banners
│   └── <picture_slug>/               #    (`create_thumbnail.py`, `create_banner.py`, `renders/`)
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

## Quick Start

```bash
# Profile, Draft, & Master Render for Short 1:
python clients/flavia/shorts/short_1/short_1.py --profile-sample 24
python clients/flavia/shorts/short_1/short_1.py --draft -o clients/flavia/shorts/short_1/renders/draft.mp4
python clients/flavia/shorts/short_1/short_1.py --master -w auto -o clients/flavia/shorts/short_1/renders/master.mp4
```
