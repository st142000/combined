# Client Multi-Format Delivery Package Rules (`client_package`)

## Scope & Purpose
Defines the canonical 8-format client delivery bundle produced by `--deliver-all` (`engine.agents.delivery_packager`) and the non-destructive `client_notes.json` feedback loop.

---

## `--deliver-all` Invocation
```bash
python -m engine.agents video_spec.yaml --deliver-all --client gridnum --project q1_launch
```
Or directly:
```bash
python -m engine.agents.delivery_packager video_spec.yaml --deliver-all --client gridnum --project q1_launch
```

---

## Required 8-Format Deliverable Bundle (`outputs/<client>/<project>/deliverables/`)

| Output File | Format / Spec | Intended Consumer |
|---|---|---|
| `main_4k.mp4` | 16:9 4K H.264 MP4 (or `--fast-dev` 480p for verification) | YouTube, website hero, broadcast |
| `shorts_9x16.mp4` | 9:16 Vertical MP4 (`1080x1920`) | Instagram Reels, YouTube Shorts, TikTok |
| `master_alpha.mov` | Apple ProRes 4444 (`yuva444p10le`, transparent BG) | Post-production NLE overlay compositing |
| `edit.fcpxml` | Final Cut Pro XML v1.9 with beat `<marker>` tags | DaVinci Resolve, Final Cut Pro, Premiere |
| `review.html` | Self-contained HTML5/Canvas player + review annotations | Client async review (`client_notes.json` export) |
| `slides.pptx` | Branded 16:9 PowerPoint deck derived from video beats | Stakeholder pitch & kickoff decks |
| `brief.pdf` | Typst vector executive brief PDF | Executive summary & sign-off archive |
| `animation.lottie` | Compliant `.lottie` archive | Web / product UI embeds |

---

## Non-Destructive Feedback Loop (`client_notes.json` -> `LayoutOverrides`)
1. Client opens `deliverables/review.html` in any browser (offline-capable, zero external CDNs).
2. Client scrubs to any frame, optionally drags a normalized bounding box `[x, y, w, h]`, adds timestamped feedback, and clicks **Export `client_notes.json`**.
3. Apply notes non-destructively in the next iteration without mutating source scene code:
   ```bash
   python -m engine.agents video_spec.yaml --deliver-all --apply-notes client_notes.json --client gridnum --project q1_launch
   ```
4. Supported `LayoutOverrides` fields:
   - `text_replacements` (slot or global find-and-replace)
   - `color_swaps` (hex `#RRGGBB` or token overrides into `palette_overrides`)
   - `font_scale_nudge` (±10% range)
   - `visibility` (show/hide beats by `beat_id`)
   - `timing_offsets_s` (±0.5 s clamped beat offset)
