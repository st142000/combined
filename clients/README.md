# Client Production Hub (`clients/`)

This directory houses all client projects, commercial deliverables, and internal channel productions.
Every client keeps **separate top-level folders for `videos/`, `shorts/`, and `pictures/`**, and each individual video, short, or picture lives inside its own **self-contained project subdirectory** with its narration audio, phase manifests, scripts, cue sheets, and renders together.

## Directory Structure

```text
clients/
├── _template/                        # Master Starter Template (clone for any new client)
│   ├── _brand/                       # Shared brand tokens (`palette.py`, `characters.py`, `backgrounds.py`, `logos/`)
│   ├── videos/<video_slug>/          # Self-contained 16:9 video (`audio/`, `planning/`, `cues/`, `scenes/`, `renders/`)
│   ├── shorts/<short_slug>/          # Self-contained 9:16 Short (`audio/`, `planning/`, `cues/`, `short_1.py`, `renders/`)
│   ├── pictures/<picture_slug>/      # Thumbnails, banners, infographics (`create_thumbnail.py`, `renders/`)
│   ├── presentations/                # PowerPoint Decks & 16:9 PDF Slides (`create_deck.py`)
│   ├── documents/                    # Technical Whitepapers & Social Carousels (`create_report.py`, `create_carousel.py`)
│   └── lottie/                       # Vector Micro-Animations & dotLottie (`create_micro_animation.py`)
│
├── gridnum/                          # In-house channel productions
└── [client_name]/                    # Isolated commercial client workspaces
```

## Quick Workflow

```bash
# 1. Clone template for a new client:
cp -r clients/_template clients/[client_name]

# 2. Customize client brand tokens:
#    clients/[client_name]/_brand/palette.py

# 3. Clone `_sample_video/`, `_sample_short/`, or `_sample_picture/` for each deliverable:
python clients/[client_name]/videos/<video_slug>/scenes/scene_1.py --profile-sample 24
python clients/[client_name]/videos/<video_slug>/scenes/scene_1.py --draft
python clients/[client_name]/videos/<video_slug>/scenes/scene_1.py --master -w auto
```
