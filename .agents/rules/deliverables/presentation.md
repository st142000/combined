# Presentation Slide Deck Rules

## Scope & Purpose
Applies when generating professional 16:9 pitch decks, technical presentations, keynote slides, and quarterly reviews in `clients/<client_name>/presentations/`.

## Architecture Contract
1. **Module Import**: Use `SlideDeck` from `engine.presentation`:
   ```python
   from engine.presentation import SlideDeck
   ```
2. **Dual-Format Export**:
   - Editable Microsoft PowerPoint: `deck.export_pptx("deck.pptx")`
   - Publication-Grade 16:9 Vector PDF: `deck.export_pdf("deck.pdf")`
3. **Curated Themes**:
   - `dark`: Deep navy (`#0d1117`), cyan accent (`#58a6ff`), high-contrast technical.
   - `midnight`: OLED black (`#070a12`), purple accent (`#a855f7`).
   - `light`: Clean studio white (`#ffffff`), royal blue accent (`#1e40af`).
   - `minimal`: Stark white, titanium slate (`#334155`), ultra-clean typography.
   - `cyberpunk`: Neon black (`#07080f`), vivid magenta (`#ec4899`).
   - `executive`: Rich charcoal (`#18181b`), champagne gold (`#eab308`).
   - `emerald`: Deep obsidian (`#061a14`), bright mint (`#10b981`).
4. **Corporate Template Ingestion**:
   Pass existing client brand templates to inherit layout masters, logos, and color palettes:
   ```python
   deck = SlideDeck(title="Investor Pitch", template="brand_template.pptx")
   ```
5. **No Graph Grid Lines Unless Requested**: Any `engine.graphs` figures generated for slides must keep grid lines disabled by default (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`) unless the user specifically asks for grid lines.

## Available Slide Types
- `add_title_slide(subtitle, presenter, date)`
- `add_slide(title, bullets, math)` (Supports LaTeX/Typst mathematical equations rendered at 300+ DPI)
- `add_split_slide(title, left_bullets, right_figure, caption)`
- `add_code_slide(title, code, lang, bullets)`
- `add_metrics_slide(title, metrics=[{"value": "...", "label": "...", "delta": "..."}])`
- `add_comparison_slide(title, columns=[{"header": "...", "badge": "...", "points": [...]}])`
- `add_timeline_slide(title, steps=[{"step": "01", "title": "...", "desc": "..."}])`
- `add_table_slide(title, headers=[...], rows=[[...]])`
- `add_quote_slide(quote, author, role, title)`
- `add_section_header_slide(number, title, subtitle)`
- `add_process_flow_slide(title, steps=[{"step": "01", "title": "...", "desc": "..."}])`
- `add_team_slide(title, members=[{"name": "...", "role": "...", "bio": "..."}])`
- `add_faq_slide(title, items=[{"q": "...", "a": "..."}])`

## Declarative Spec Path (AI Agents)
AI agents can generate presentations without executing Python code via JSON/YAML specs:
```json
{
  "deliverable": "presentation",
  "title": "Agentic Architecture",
  "theme": "midnight",
  "slides": [
    {"type": "title", "subtitle": "Autonomous Design"},
    {"type": "metrics", "title": "System KPIs", "metrics": [{"value": "0.4ms", "label": "Latency", "delta": "10x"}]}
  ]
}
```
Compile via: `python -m engine.agents.spec_compiler spec.json -o output.pptx`

