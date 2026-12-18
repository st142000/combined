# Gridnum Brand Identity & Design System (Cinema-Documentary Standard)

Official brand guidelines, design tokens, and visual effect rules for **Gridnum** — permanently calibrated to the cinema-documentary visual standard pioneered in `all_of_maths/scenes/scene_3.py`.

---

## 1. Brand Philosophy & Aesthetic Pillars

1. **Warm Cosmic Obsidian Canvas (`aurora_studio`)**: Backgrounds render on warm obsidian-slate (`#0a0c12` → `#141822`) with velvety Steel Sapphire, Glacier Teal, and Warm Umber aurora blooms plus `0.042` matte film grain — avoiding both harsh flat `#000000` black and murky radial vignettes.
2. **Desaturated Cinema Accents (10% Focus, Zero Neon Glare)**: High-saturation neon (`#00E5FF`) is permanently retired in favor of optical cinema pigments: **Glacier Cerulean (`#68C6DE`)**, **Steel Sapphire (`#5C92D6`)**, **Periwinkle-Iris (`#9A94E2`)**, **Champagne Amber-Gold (`#EEBA62`)**, **Editorial Coral-Rose (`#E87276`)**, and **Soft Sage-Emerald (`#6CCEA6`)**.
3. **Frosted Glassmorphic Cards & Specular Hairlines**: Structural containers (`draw_studio_panel(..., variant="glass_card")` / `draw_sdf_card_to_canvas`) use translucent slate fills (`#121620` → `#181c28`), `135°` accent tint washes, cool-silver hairline top-rims (`COLOR_RIM_LIGHT = #d8e0f0`), subtle inner bevels, and soft corner blooms.
4. **Editorial Typography & Gridless Diagrams**: Display lockups use `Oswald-Bold` `92pt` in Warm Ivory Pearl (`#f6f4ee`) with a soft `240px` ambient halo and glowing `draw_faded_divider` underline. Mathematical plots (`LineGraph`) run strictly gridless (`show_grid=False`) on brushed pewter axes (`#7e889e`) with leading tracer beads and exact `coords_to_world()` `draw_curve_callout_pill` pins.
5. **Matte 3D + 2.5D Presenter Lighting (`GRIDNUM_HOST_COMPOSITE`)**: Locked Gridnum host identity (`pewter glasses`, `eye_contact_camera=True`) rendered via `draw_studio_composited_character` with matte saturation (`0.84`), subtle obsidian lift (`(12, 16, 26)`), Glacier/Sapphire/Iris dual rim lights, and clean camera-locked micro-motion (`camera_drift=False`).

---

## 2. The 60-30-10 Spatial Balance Rule

| Ratio | Layer | Role & Application | Tokens |
| :---: | :--- | :--- | :--- |
| **60%** | **Spatial Baseline & Void** | Warm obsidian aurora backdrop, matte canvas void. | `COLOR_BG_VOID`, `COLOR_BG_DARK`, `COLOR_BG_SURFACE`, `COLOR_BG_PANEL` |
| **30%** | **Structural Neutrals & Ink** | Glassmorphic cards, brushed pewter axes, specular hairlines, body & display ink. | `STUDIO_INK_HERO`, `STUDIO_INK_PRIMARY`, `STUDIO_INK_DIM`, `COLOR_AXIS`, `COLOR_RIM_LIGHT`, `COLOR_BORDER` |
| **10%** | **Studio Accent Pigments** | Hero variables, active curves, focal brackets, breakthroughs, rim lights. | `STUDIO_GLACIER`, `STUDIO_SAPPHIRE`, `STUDIO_IRIS`, `STUDIO_AMBER`, `STUDIO_CORAL`, `STUDIO_SAGE` |

---

## 3. Master Design Tokens (`palette.py`)

All Gridnum scenes, videos, Shorts, presentations, and documents must import tokens from [`clients.gridnum._brand.palette`](./palette.py):

```python
from clients.gridnum._brand.backgrounds import aurora_studio
from clients.gridnum._brand.characters import GRIDNUM_HOST_COMPOSITE
from clients.gridnum._brand.palette import (
    COLOR_BG_VOID, COLOR_BG_SURFACE, COLOR_BG_PANEL, COLOR_BG_CARD, COLOR_RIM_LIGHT,
    STUDIO_INK_HERO, STUDIO_INK_PRIMARY, STUDIO_INK_DIM, STUDIO_AXIS,
    STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_IRIS, STUDIO_AMBER, STUDIO_CORAL, STUDIO_SAGE,
    COLOR_BRAND_PRIMARY, COLOR_BRAND_SECONDARY, COLOR_ACCENT_GOLD,
    GRIDNUM_STUDIO_EFFECTS, RAMP_QUANTUM, RAMP_SPACETIME,
    to_skia, to_rgba, to_hex, get_luminous_spec,
)
```

### Color Token Reference Table

| Category | Token / Alias | RGB Value | Hex | Usage / Intent |
| :--- | :--- | :---: | :---: | :--- |
| **Canvas** | `COLOR_BG_VOID` | `(10, 12, 18)` | `#0a0c12` | Warm cosmic obsidian void (`aurora_studio` dark end) |
| **Canvas** | `COLOR_BG_DARK` | `(14, 17, 26)` | `#0e111a` | Primary 4K video canvas |
| **Canvas** | `COLOR_BG_SURFACE` | `(20, 24, 34)` | `#141822` | Warm slate surface (`aurora_studio` bright end) |
| **Panel** | `COLOR_BG_PANEL` / `COLOR_BG_CARD` | `(18, 22, 32)` / `(24, 28, 40)` | `#121620` / `#181c28` | Frosted glassmorphic panels & cards |
| **Rim** | `COLOR_RIM_LIGHT` | `(216, 224, 240)` | `#d8e0f0` | Specular hairline top-rim border on glass cards |
| **Axes** | `STUDIO_AXIS` / `COLOR_AXIS` | `(126, 136, 158)` | `#7e889e` | Brushed pewter coordinate axes, fulcrums & lattice guides |
| **Accent** | `STUDIO_GLACIER` (`COLOR_CYAN_GLOW`) | `(104, 198, 222)` | `#68c6de` | Glacier Cerulean — primary unknown `x`, linear curves, ties |
| **Accent** | `STUDIO_SAPPHIRE` (`COLOR_NEON_BLUE`) | `(92, 146, 214)` | `#5c92d6` | Steel Sapphire — vector fields, studio depth & rim fill |
| **Accent** | `STUDIO_IRIS` (`COLOR_VIOLET_DEPTH`) | `(154, 148, 226)` | `#9a94e2` | Periwinkle-Iris — secondary variables `y`/`z`, multi-D space |
| **Accent** | `STUDIO_AMBER` (`COLOR_ACCENT_GOLD`) | `(238, 186, 98)` | `#eeba62` | Champagne Amber-Gold — solved values, quadratics, basis `j` |
| **Accent** | `STUDIO_CORAL` (`COLOR_ACCENT_PINK`) | `(232, 114, 118)` | `#e87276` | Editorial Coral-Rose — missing `?`, tension contrast |
| **Accent** | `STUDIO_SAGE` (`COLOR_ACCENT_EMERALD`) | `(108, 206, 166)` | `#6ccea6` | Soft Sage-Emerald — equilibrium lock, verified invariant |
| **Text** | `STUDIO_INK_HERO` (`COLOR_TEXT_HERO`) | `(246, 244, 238)` | `#f6f4ee` | Warm Ivory Pearl display headlines & hero matrices |
| **Text** | `STUDIO_INK_PRIMARY` (`COLOR_TEXT_PRIMARY`) | `(234, 236, 242)` | `#eaeef2` | Alabaster primary formulas & UI titles |
| **Text** | `STUDIO_INK_DIM` (`COLOR_TEXT_DIM`) | `(148, 156, 176)` | `#949cb0` | Pewter slate delimiters, `"vs"`, & captions |

---

## 4. Verification & Brand Asset Regeneration

```bash
python clients/gridnum/_brand/check_backgrounds.py
python clients/gridnum/_brand/check_characters.py
python clients/gridnum/_brand/logo.py
python clients/gridnum/_brand/channel_watermark.py
python clients/gridnum/_brand/banner.py
```
