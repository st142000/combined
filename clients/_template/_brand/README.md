# Client Brand Kit (`_brand/`)

This directory houses the foundational brand identity assets for this client.
Every deliverable across videos, presentations, documents, thumbnails, and Lottie animations draws directly from these tokens.

## Files
- `palette.py`: The single source of truth for all brand colors, surface elevations, text tokens, and gradient ramps.
- `characters.py`: Client character roster (`CLIENT_CHARACTERS`, `DEFAULT_CHARACTER`), brand-colored outfits, face deformations, and client-specific Skia overlay layers.
- `backgrounds.py`: Client studio backdrops (`CLIENT_BACKGROUNDS`, `DEFAULT_BACKGROUND`) resolved via `resolve_background(...)`.
- `audio_profile.json` *(optional)*: Calibrated per-client Phase 1 audio cleaning & pacing preset (`profile_client_audio(...)` auto-loaded by `ingest_client_narration`).
- `voice.json` *(optional)*: Client Voice Bible (`voice_name`, `language_code`, `short`/`explainer` style prompts, `pronunciation_glossary`, `target_wpm`) auto-loaded by `scripts/generate_voice.py`.
- `check_characters.py`: Validates every character in `characters.py` (`--test`) and exports roster/5-pose check sheets (`--poses`, `--pdf`).
- `logos/`: Vector and high-resolution PNG assets for the client's logo, icon, and watermarks.

## How to Customize for a New Client

When onboarding a new client, customize `palette.py` following the **60-30-10 Brand Architecture**:

1. **60% Surfaces & Void (`COLOR_BG_*`)**:
   - Set `COLOR_BG_VOID` to the client's tinted dark void (e.g., deep obsidian navy for tech, deep charcoal for finance, or dark forest for eco). Never use dead flat `(0, 0, 0)`.
   - Set `COLOR_BG_CARD` and `COLOR_BG_SURFACE` with +6 to +12 lightness steps above the void.
2. **30% Typography & Structural Neutrals (`COLOR_TEXT_*`, `COLOR_BORDER_*`)**:
   - Use tinted ice-whites for `COLOR_TEXT_PRIMARY` to avoid digital eye glare while maintaining $\ge 7:1$ WCAG AAA contrast.
3. **10% Brand Identity Accents (`COLOR_BRAND_*`, `COLOR_ACCENT_*`)**:
   - Set `COLOR_BRAND_PRIMARY` to the client's signature hue.
   - Set `COLOR_BRAND_SECONDARY` to a complementary or harmonic analog hue (approx. 30° to 60° on the color wheel).
   - Set `COLOR_ACCENT_GOLD` for milestones, achievements, and callout badges.

## Multi-Tier Luminous Shading Contract (For Motion & Skia)
For neon or glowing elements in video scenes, use the 4-tier vector synthesis pattern:
1. **Outer Bloom**: Wide soft blur (`StrokeWidth = 12-28px`, `blur = 8-12px`, $\alpha = 80-130$).
2. **Mid Radiant Aura**: Focused chromatic glow (`StrokeWidth = 8-18px`, `blur = 2.5-4px`, $\alpha = 150-240$).
3. **Solid Chroma Core**: The pure brand accent (`StrokeWidth = 4-6px`, $\alpha = 255$).
4. **Platinum Centerline**: Pin-sharp pure white highlight (`StrokeWidth = 1.5-2.2px`, $\alpha = 240-255$).

