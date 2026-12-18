# Social Media Carousel Rules (LinkedIn & Instagram)

## Scope & Purpose
Applies when generating high-conversion multi-page swipe carousels for LinkedIn and Instagram in `clients/<client_name>/documents/`.

## Architecture Contract
1. **Module Import**: Use `PDFCarousel` from `engine.documents`:
   ```python
   from engine.documents import PDFCarousel
   ```
2. **Presets**:
   - `linkedin_portrait`: 1080x1350 (4:5 ratio, maximum LinkedIn mobile vertical real estate).
   - `instagram_portrait`: 1080x1350 (4:5 ratio for Instagram feed).
   - `square`: 1080x1080 (1:1 standard square).
3. **Themes**:
   - `dark`: Obsidian blue (`#0b0f19`), electric cyan accent (`#00e5ff`).
   - `midnight`: OLED black (`#070a12`), vivid violet (`#a855f7`).
   - `light`: Crisp white (`#ffffff`), electric blue (`#2563eb`).
   - `cyberpunk`: Neon black (`#07080f`), hot magenta (`#ec4899`).
   - `emerald`: Obsidian green (`#061a14`), bright mint (`#10b981`).
4. **Export Modes**:
   - LinkedIn Native PDF: `carousel.save("carousel.pdf")`
   - Instagram Multi-Image Sequence: `carousel.export_images("output_dir/", ppi=72)`
5. **No Graph Grid Lines Unless Requested**: Any charts generated via `engine.graphs` for `add_split_slide()` figures must keep grid lines disabled by default (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`) unless the user explicitly asks for grid lines.

## Available Slide Types
- `add_cover_slide(headline, subtitle, tag, swipe_hint)`: High-CTR hook cover slide.
- `add_content_slide(step, title, points, takeaway, math)`: Educational breakdown card with formula and takeaway badge.
- `add_split_slide(step, title, text, image_path)`: Side-by-side text and technical diagram/mockup.
- `add_quote_slide(quote, author, role)`: Authority testimonial or pull quote.
- `add_checklist_slide(title, items, summary)`: Summary checklist / recap.
- `add_cta_slide(headline, subtext, handle, button_label, website)`: Final conversion slide.

## Declarative Spec Path (AI Agents)
Generate carousels via declarative JSON/YAML:
```json
{
  "deliverable": "carousel",
  "preset": "linkedin_portrait",
  "theme": "dark",
  "author_name": "Chief Architect",
  "handle": "@antigravity",
  "brand_tag": "AGENTIC SPEC",
  "slides": [
    {"type": "cover", "headline": "How to Automate Digital Assets", "subtitle": "A deterministic pipeline."},
    {"type": "content", "step": "01", "title": "Zero Code Execution", "points": ["Declarative JSON", "Native Typst & Skia"]}
  ]
}
```
Compile via: `python -m engine.agents.spec_compiler spec.json -o carousel.pdf`

