# Technical & Business Document Rules

## Scope & Purpose
Applies when generating publication-grade whitepapers, technical specifications, research reports, and client briefs in `clients/<client_name>/documents/`.

## Architecture Contract
1. **Module Import**: Use `PDFDocument` from `engine.documents`:
   ```python
   from engine.documents import PDFDocument
   ```
2. **Compilation**: Built on Typst with an autonomous self-healing multi-pass compiler.
3. **Themes**:
   - `corporate`: Crisp white, navy headers (`#1e40af`), slate body text, clean borders.
   - `editorial`: Warm ivory (`#fcfbf9`), deep crimson headers (`#991b1b`), classic serif feel.
   - `dark_terminal`: Obsidian navy (`#0a0e17`), electric cyan (`#00e5ff`), Fira Code font.
   - `cyberpunk`: Deep black, neon pink (`#ec4899`), high-contrast dark mode.
   - `minimal`: Stark monochrome, slate accents (`#4b5563`).
   - `emerald`: Forest deep green/black, mint green accents (`#10b981`).
4. **No Graph Grid Lines Unless Requested**: When generating or embedding any `engine.graphs` plots (`LineGraph`, `BarChart`, `Histogram`, `ScatterPlot`, `RiemannArea`, `Axes`, `PolarGraph`) as figures/SVGs into documents, keep graph grid lines `False` by default (`show_grid=False`, `show_x_grid=False`, `show_y_grid=False`) unless specifically asked for grid lines.

## Available Content Blocks
- `add_abstract(text)`: Formatted academic/executive abstract summary card.
- `add_kpi_cards(metrics=[{"value": "$4.2M", "label": "ARR", "delta": "+45%"}])`: Side-by-side metric cards.
- `add_heading(text, level=1)`: Section headings (levels 1-4).
- `add_paragraph(text)`: Body copy with Typst formatting.
- `add_quote(quote, author, role)`: Styled pull quote with accent border.
- `add_math(equation, block=True)`: Typst or LaTeX equation. (Self-healing unknown variables).
- `add_code(code, lang="python")`: Syntax-highlighted code listing.
- `add_key_value_list({"Param": "Value"})`: Two-column parameter specification table.
- `add_columns(columns=[...], ratios=["1fr", "2fr"])`: Multi-column side-by-side layout.
- `add_timeline(milestones=[{"step": "Q1", "title": "Launch", "desc": "..."}])`: Horizontal roadmap.
- `add_checklist(items=[("Task 1", True), ("Task 2", False)])`: Actionable status checklist.
- `add_table(headers=[...], rows=[[...]])`: Data table with styled header.
- `add_data_table(csv_string_or_records)`: Render data table from CSV string or dict list.
- `add_callout(title, body, kind="info")`: Card with accent border (`info`, `success`, `warning`, `note`).
- `add_figure(image_path, caption, width)`: Raster or vector diagram.
- `add_svg(svg_content_or_path, caption, width)`: Direct inline SVG rendering.

## Declarative Spec Path (AI Agents)
Generate complete whitepapers via declarative JSON/YAML:
```json
{
  "deliverable": "document",
  "title": "Autonomous Agent Infrastructure",
  "theme": "corporate",
  "blocks": [
    {"type": "abstract", "text": "Executive summary of declarative synthesis."},
    {"type": "heading", "text": "1. Mathematical Proof", "level": 1},
    {"type": "math", "equation": "E = m c^2"},
    {"type": "kpis", "metrics": [{"value": "100%", "label": "Coverage", "delta": "Verified"}]}
  ]
}
```
Compile via: `python -m engine.agents.spec_compiler spec.json -o report.pdf`

