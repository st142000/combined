# Marketing Graphics & Thumbnail Studio Rules

## Scope & Purpose
Applies when generating YouTube thumbnails, social channel banners, OpenGraph preview cards, wallpapers, and promotional graphics inside per-deliverable folders under `clients/<client_name>/pictures/<picture_slug>/` (with exported assets in `<project_dir>/renders/`).

## Architecture Contract
1. **Module Import**: Use `GraphicCanvas` from `engine.graphics`:
   ```python
   from engine.graphics import GraphicCanvas
   ```
2. **Platform Presets**:
   - `youtube_thumbnail`: 1280x720 (16:9 standard high-CTR thumbnail)
   - `youtube_banner`: 2560x1440 (Channel header banner)
   - `twitter_header`: 1500x500 (3:1 banner)
   - `linkedin_banner`: 1584x396 (4:1 professional banner)
   - `instagram_post`: 1080x1080 (1:1 square)
   - `instagram_story`: 1080x1920 (9:16 vertical)
   - `og_image`: 1200x630 (Social sharing OpenGraph card)
3. **Procedural Mockups**:
   - `canvas.add_macos_window(rect, title, content_surface, dark_mode)`
   - `canvas.add_browser_frame(rect, url, content_surface, dark_mode)`
   - `canvas.add_phone_mockup(center, height, screen_surface)`: iPhone 16 Pro mockup with dynamic island.
   - `canvas.add_laptop_mockup(center, width, screen_surface)`: MacBook Pro aluminum mockup.
4. **High-CTR Visual Elements**:
   - `canvas.add_curved_arrow(start, end, control, color, width)`: Smooth Bézier pointer arrow.
   - `canvas.add_emphasis_ring(center, radius, color, stroke_width)`: Curiosity circle callout.
   - `canvas.add_versus_badge(center, text="VS", radius=44)`: High-energy comparison medallion.
   - `canvas.add_stat_card(pos, value, label, delta, width, height)`: Floating KPI card.
   - `canvas.add_badge(text, pos, font_size, text_color, border_color)`: Category pill.
   - `canvas.add_headline(title, subtitle, pos, size)`: Multi-line high-impact text.
   - `canvas.add_formula(expression, pos, font_size)`: Typst/LaTeX mathematical equation.
   - **No Graph Grid Lines Unless Requested**: Keep grid lines disabled (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`) on any `engine.graphs` charts composited into graphics unless explicitly requested.

## Batch A/B Testing & Multiplatform Suite
- Generate multiple thumbnail variations:
  ```python
  from engine.graphics.batch import generate_thumbnail_variants
  generate_thumbnail_variants(base_spec, variants=[{"headline": "A"}, {"headline": "B"}], output_dir="a_b_test/")
  ```
- Generate a multi-platform brand kit in one call:
  ```python
  from engine.graphics.batch import generate_multiplatform_suite
  generate_multiplatform_suite(title="Brand", tag="STUDIO", output_dir="suite/")
  ```

## Declarative Spec Path (AI Agents)
Generate graphics via declarative JSON/YAML:
```json
{
  "deliverable": "graphic",
  "preset": "youtube_thumbnail",
  "background": {
    "type": "gradient",
    "top": [10, 16, 28],
    "bottom": [4, 7, 14],
    "glow": {"center": [960, 360], "radius": 400, "color": [0, 229, 255], "alpha": 0.3}
  },
  "elements": [
    {"type": "badge", "text": "ENGINE 2.0", "pos": [80, 80]},
    {"type": "headline", "title": "BUILD 10X FASTER", "pos": [80, 160], "size": 60},
    {"type": "stat_card", "pos": [80, 400], "value": "100%", "label": "Vector Quality"}
  ]
}
```
Compile via: `python -m engine.agents.spec_compiler spec.json -o thumbnail.png`

