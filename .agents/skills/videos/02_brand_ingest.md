# Skill: Brand Ingest (`02_brand_ingest` — Phase 2)

## Purpose
Extract a client's visual identity (canvas voids, structural neutrals, high-energy accents, semantic colors, and typography) and persist canonical tokens inside `clients/<client_name>/_brand/palette.py` (`CLIENT_PALETTE` and/or `COLOR_*` studio constants).

---

## Trigger
Activate during **Phase 2**, after narration ingest (`01_narration_ingest`) and before beat planning (`03_beat_planner`) or scene authoring. If `clients/<client_name>/_brand/palette.py` already exists, verify its token names and contrast ratios rather than overwriting verified tokens.

---

## Inputs Required
| Field | Description |
|---|---|
| `client_name` | Slug under `clients/<client_name>/` (e.g. `gridnum`, `acme`) |
| `brand_brief` | Colors (hex/RGB), logo path (SVG/PNG), and font preferences |

---

## Required `CLIENT_PALETTE` Token Contract
Every `clients/<client_name>/_brand/palette.py` MUST export `CLIENT_PALETTE: Dict[str, Tuple[int, int, int]]` with these core keys consumed by `engine.blocks` and `engine.agents.video_compiler`:

| Token | Role (60-30-10) | Guidance |
|---|---|---|
| `BG` | **60% Canvas Void** | Deep tinted background (avoid `#000000` dead black, e.g. `(5, 8, 18)`) |
| `BG_DEEP` | Deeper backdrop | Sub-canvas elevation `(2, 4, 10)` |
| `SURFACE` | **30% Structural Neutral** | Secondary containers / panels |
| `CARD` | **30% Card Fill** | Distinct from `BG` by at least 6–12 RGB units per channel |
| `BORDER` | Structural stroke | Low-contrast hairline border around cards |
| `BORDER_HOT` | Active border contrast | High-emphasis border for focal cards and active panels |
| `ACCENT` | **10% Primary Brand Energy** | High-saturation highlight, active strokes, kinetic underlines |
| `SECONDARY` | Secondary data/accent | Complementary accent for charts & secondary nodes |
| `TERTIARY` | Optional third accent | Multi-series charts, layers |
| `GOLD` | Milestone / badge accent | Callouts, achievements, KPI highlights |
| `WHITE` | Pure peak highlight | Hero headlines & luminous vector centerlines |
| `TEXT_MAIN` | Primary headline text | Off-white tinted for optical comfort |
| `TEXT_BODY` | Explanatory prose | Readable secondary foreground |
| `MUTED` | Captions / metadata | Subtle labels, coordinates, step tags |

---

## Step-by-Step Procedure

### Step 1 — Check Existing Brand Directory
Inspect `clients/<client_name>/_brand/palette.py`:
- If present, load and verify `CLIENT_PALETTE` via:
  ```python
  from engine.agents.video_compiler import load_client_palette
  pal = load_client_palette("<client_name>")
  ```
- Confirm all 14 core keys above exist and values are 3-tuples `(R, G, B)` in `0..255`.

### Step 2 — Author / Update `clients/<client_name>/_brand/palette.py`
If creating a new client brand:
1. Convert any client hex codes (`#RRGGBB`) to `(R, G, B)` tuples.
2. Derive tinted `BG`, `SURFACE`, `CARD`, and `BORDER` neutrals shifted toward the primary hue instead of sterile gray.
3. Verify `TEXT_MAIN` vs `BG` and `TEXT_BODY` vs `CARD` meet WCAG AA contrast (>= 4.5:1).
4. Keep `ACCENT` / `SECONDARY` coverage strictly under 15% of visual area (60-30-10 rule).

### Step 3 — Verify Logo, Characters, Backgrounds & Typography Assets
- Place vector logos under `clients/<client_name>/_brand/` (SVG preferred over raster PNG).
- Confirm font filenames exist inside `engine/fonts/` (or document overrides in `_brand/palette.py`).
- Author/verify `clients/<client_name>/_brand/characters.py` (`CLIENT_CHARACTERS`, `DEFAULT_CHARACTER = "host"`) and `clients/<client_name>/_brand/backgrounds.py` (`CLIENT_BACKGROUNDS`, `DEFAULT_BACKGROUND` + topic-specific alternatives):
  - **One Canonical Channel Host + Video-Adaptive Wardrobe & Lighting:** Lock permanent identity anchors in `_brand/characters.py` (`face_shape`, `skin_tone`, `hair_style`, `hair_color`, `body_type`, and signature `glasses_style` / `glasses_color` such as `STUDIO_GLASSES_PEWTER`) and power wardrobe variants via `apply_video_wardrobe(...)` (`outfit="suit"|"smart"|"casual"|"t_shirt"`, low-chroma garments + muted video `accent_color` on ties/trim) so scenes resolve them via `resolve_character_config(..., wardrobe=...)`.
- NEVER hardcode raw hex strings inside scene or block Python files; always read tokens via `BlockSpec.color(...)` or `palette.py`.
