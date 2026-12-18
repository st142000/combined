"""
Studio Audio Library Organizer & Acoustic Catalog Builder.

Arranges `background_music/` into 8 editorial mood suites and `sound_effects/` into
9 studio foley categories, then builds `catalog.json` files with real measured
acoustics (BPM, voice-band energy, active onset trims, and loudness gain offsets)
for `engine.audio.sound_director.SoundDirector`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
MUSIC_DIR = ROOT_DIR / "background_music"
SFX_DIR = ROOT_DIR / "sound_effects"

AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}

# ── Music Suite Mapping (src filename -> (suite_folder, clean_filename, mood_tags, description)) ──

MUSIC_SUITE_MAP: Dict[str, Tuple[str, str, List[str], str]] = {
    # 01: Curious Intellect (science, psychology, math, explainers)
    "Intellectual_Curiosity.wav": (
        "01_curious_intellect", "intellectual_curiosity.wav",
        ["curious", "science", "psychology", "explainer", "ambient", "educational"],
        "Warm inquisitive pulses tailored for psychology, science, and explainer storytelling.",
    ),
    "Clinical_&_Precise.wav": (
        "01_curious_intellect", "clinical_and_precise.wav",
        ["clinical", "science", "neuroscience", "precise", "clean", "analytics"],
        "Crisp clinical instrumentation with ultra-low vocal-band clash for neuroscience and data topics.",
    ),
    "clinical_piano_diverging_strings_golden_evolutionary.wav": (
        "01_curious_intellect", "clinical_piano_diverging_strings.wav",
        ["piano", "strings", "curious", "evolutionary", "warm", "psychology"],
        "Clinical felt piano evolving with diverging warm strings for conceptual reveals.",
    ),
    "Thinking.wav": (
        "01_curious_intellect", "thinking.wav",
        ["thinking", "analytical", "problem_solving", "curious", "focus"],
        "Reflective analytical groove ideal for reasoning steps and derivations.",
    ),
    "scattered_clockwork_diagonal_reveal_orchestral_bloom.wav": (
        "01_curious_intellect", "scattered_clockwork_orchestral_bloom.wav",
        ["clockwork", "orchestral", "reveal", "discovery", "math"],
        "Intricate clockwork plucks opening into a lush orchestral reveal.",
    ),
    "wondrous_orchestral_marimba_cascading_luminous.wav": (
        "01_curious_intellect", "wondrous_orchestral_marimba.wav",
        ["marimba", "orchestral", "wonder", "educational", "bright"],
        "Cascading marimba and bright orchestral textures for structured insights.",
    ),

    # 02: Mystery & Investigation
    "Mystery_&_Investigation.wav": (
        "02_mystery_and_investigation", "mystery_and_investigation.wav",
        ["mystery", "investigation", "documentary", "deep_dive", "hidden"],
        "Inquisitive investigative bed for uncovering blind spots and hidden causes.",
    ),
    "dark_cinematic_electronic_mysterious_building.wav": (
        "02_mystery_and_investigation", "dark_cinematic_electronic_building.wav",
        ["dark", "cinematic", "electronic", "mystery", "building"],
        "Slow-building dark electronic tension for rising stakes.",
    ),
    "hypnotic_flowing_to_tense_cinematic_ambient.wav": (
        "02_mystery_and_investigation", "hypnotic_flowing_cinematic_ambient.wav",
        ["hypnotic", "ambient", "cinematic", "tense", "psychology"],
        "Zero-clash ambient flow shifting subtly into cinematic focus.",
    ),
    "sparse_piano_dark_ambient_diagonal_fracture_vast.wav": (
        "02_mystery_and_investigation", "sparse_piano_dark_ambient.wav",
        ["piano", "dark_ambient", "sparse", "vast", "deep"],
        "Minimalist sparse piano over spacious dark ambience.",
    ),
    "Eerie_&_Uncanny.wav": (
        "02_mystery_and_investigation", "eerie_and_uncanny.wav",
        ["eerie", "uncanny", "mystery", "paradox"],
        "Uncanny atmospheric bed for counter-intuitive paradoxes.",
    ),

    # 03: Deception, Tension & Suspense
    "Deception_&_False_Comfort.wav": (
        "03_deception_tension_and_suspense", "deception_and_false_comfort.wav",
        ["deception", "illusion", "paradox", "tension", "bias"],
        "Deceptively warm bed with subtle unease — ideal for overconfidence & cognitive traps.",
    ),
    "Suspense_&_Anticipation.wav": (
        "03_deception_tension_and_suspense", "suspense_and_anticipation.wav",
        ["suspense", "anticipation", "hook", "stakes"],
        "Low sub suspense bed leaving total clarity for dialogue.",
    ),
    "Tension_&_Dread.wav": (
        "03_deception_tension_and_suspense", "tension_and_dread.wav",
        ["tension", "dread", "warning", "risk"],
        "Deep ominous tension underscore.",
    ),
    "Urgency_&_Panic.wav": (
        "03_deception_tension_and_suspense", "urgency_and_panic.wav",
        ["urgency", "fast", "crisis", "deadline"],
        "High-urgency rhythmic underscore for escalating threats.",
    ),
    "dark_synthwave_cold_glitchy_shockwave.wav": (
        "03_deception_tension_and_suspense", "dark_synthwave_cold_glitchy.wav",
        ["synthwave", "dark", "glitch", "cyber", "tech_risk"],
        "Cold glitchy synthwave texture for AI/security warnings.",
    ),

    # 04: Breakthrough & Triumph
    "clean_horizon_resolve.wav": (
        "04_breakthrough_and_triumph", "clean_horizon_resolve.wav",
        ["breakthrough", "triumph", "strings", "piano", "uplifting", "resolve"],
        "Warm resonant piano arpeggio and cello-string swell resolving cleanly with an open vocal pocket.",
    ),
    "eureka_harmonic_bloom.wav": (
        "04_breakthrough_and_triumph", "eureka_harmonic_bloom.wav",
        ["eureka", "insight", "piano", "harp", "bloom", "breakthrough"],
        "Crisp felt piano motif and soaring string bloom leading to a confident harmonic breakthrough.",
    ),
    "Revelation_&_Breakthrough.wav": (
        "04_breakthrough_and_triumph", "revelation_and_breakthrough.wav",
        ["revelation", "breakthrough", "climax", "uplifting", "resolution"],
        "Radiant breakthrough swell for key takeaways and aha moments.",
    ),
    "Awe_&_Wonder.wav": (
        "04_breakthrough_and_triumph", "awe_and_wonder.wav",
        ["awe", "wonder", "inspiring", "ambient", "discovery"],
        "Expansive sense of wonder without harsh midrange.",
    ),
    "warm_organic_orchestral_harp_golden_wonder.wav": (
        "04_breakthrough_and_triumph", "warm_organic_orchestral_harp.wav",
        ["harp", "orchestral", "warm", "wisdom", "closing"],
        "Warm harp and orchestral bloom suited for wisdom & reflection closes.",
    ),
    "vast_network_pulsing_electronic_gold_resolving.wav": (
        "04_breakthrough_and_triumph", "vast_network_pulsing_resolving.wav",
        ["network", "electronic", "resolving", "systems", "gold"],
        "Connected electronic pulses resolving warmly.",
    ),

    # 05: Clean Minimal & Tech
    "clean_minimal_electronic_focused_building_resolving.wav": (
        "05_clean_minimal_and_tech", "clean_minimal_electronic_resolving.wav",
        ["minimal", "clean", "tech", "focused", "corporate", "modern"],
        "Clean minimal electronic underscore building softly under technical explanations.",
    ),
    "harmonic_layering_sine_electronic_decompose_rebuild.wav": (
        "05_clean_minimal_and_tech", "harmonic_layering_sine_rebuild.wav",
        ["harmonic", "electronic", "math", "systems", "tech"],
        "Precision harmonic layers evolving over clean electronic pulse.",
    ),
    "resonant_sine_ambient_interference_frozen_harmonic.wav": (
        "05_clean_minimal_and_tech", "resonant_sine_ambient_interference.wav",
        ["ambient", "minimal", "math", "physics", "frozen"],
        "Ultra-clean resonant ambient texture with zero speech interference.",
    ),
    "same rithym.wav": (
        "05_clean_minimal_and_tech", "steady_pulse.wav",
        ["steady", "minimal", "rhythm", "coding", "tutorial"],
        "Consistent steady rhythmic pulse for tutorials and workflows.",
    ),
    "momentum.wav": (
        "05_clean_minimal_and_tech", "momentum.wav",
        ["momentum", "tech", "growth", "saas", "forward"],
        "Forward-driving modern SaaS/product momentum bed.",
    ),

    # 06: Calm Organic & Reflective
    "warm_felt_piano_reflection.wav": (
        "06_calm_organic_and_reflective", "warm_felt_piano_reflection.wav",
        ["calm", "felt_piano", "warm", "organic", "documentary", "reflection"],
        "Intimate 30.5s warm felt piano with deep cello sustain and gentle pad resolve, engineered with an ultra-clean speech pocket.",
    ),
    "warm_acoustic_chamber.wav": (
        "06_calm_organic_and_reflective", "warm_acoustic_chamber.wav",
        ["acoustic", "guitar", "contrabass", "calm", "organic", "intimate"],
        "Intimate fingerpicked nylon acoustic guitar and bowed upright contrabass without percussion clutter.",
    ),
    "dawn_ambient_marimba.wav": (
        "06_calm_organic_and_reflective", "dawn_ambient_marimba.wav",
        ["calm", "marimba", "ambient", "warm", "organic", "hopeful"],
        "Gentle wooden marimba motifs with muted electric piano warmth and clean vocal pocket.",
    ),
    "Organic_&_Natural.wav": (
        "06_calm_organic_and_reflective", "organic_and_natural.wav",
        ["organic", "natural", "biology", "human", "soft"],
        "Earthy organic underscore suited for biology and lifestyle topics.",
    ),
    "Melancholy_&_Reflection.wav": (
        "06_calm_organic_and_reflective", "melancholy_and_reflection.wav",
        ["melancholy", "reflection", "story", "intimate"],
        "Quiet introspective reflection track.",
    ),
    "mystrical _sad.wav": (
        "06_calm_organic_and_reflective", "mystical_sad.wav",
        ["mystical", "sad", "melancholy", "ambient"],
        "Sorrowful mystical texture.",
    ),

    # 07: Cosmic & Transcendent
    "nebula_sub_drift.wav": (
        "07_cosmic_and_transcendent", "nebula_sub_drift.wav",
        ["cosmic", "sub", "ambient", "space", "deep", "voice_clean"],
        "Deep sub-bass drone and wide analog cosmic pads engineered for clean spoken narration.",
    ),
    "orbital_horizon_strings.wav": (
        "07_cosmic_and_transcendent", "orbital_horizon_strings.wav",
        ["cosmic", "strings", "cello", "orchestral", "expansive", "space"],
        "Slow cello and viola ostinato with airy cosmic string sustains and clean dialogue pocket.",
    ),
    "quantum_scale_pulse.wav": (
        "07_cosmic_and_transcendent", "quantum_scale_pulse.wav",
        ["cosmic", "quantum", "physics", "pulse", "analog", "systems"],
        "Analog Moog bass pulse with muted string harmonics and evolving dark glass synth atmosphere.",
    ),
    "Cosmic_&_Infinite_Scale.wav": (
        "07_cosmic_and_transcendent", "cosmic_and_infinite_scale.wav",
        ["cosmic", "space", "infinite", "philosophy", "scale"],
        "Expansive cosmic ambient texture for macro-scale ideas.",
    ),
    "dark_orchestral_ambient_fracturing_transcendent.wav": (
        "07_cosmic_and_transcendent", "dark_orchestral_transcendent.wav",
        ["orchestral", "transcendent", "epic", "dark", "climax"],
        "Deep orchestral ambient swell moving toward transcendence.",
    ),

    # 08: Energetic, Quirky & Retro
    "Excitement_&_Energy.wav": (
        "08_energetic_quirky_and_retro", "excitement_and_energy.wav",
        ["energetic", "exciting", "upbeat", "hook", "viral"],
        "High-energy driving groove for fast-paced hooks and launches.",
    ),
    "excited.wav": (
        "08_energetic_quirky_and_retro", "excited.wav",
        ["excited", "upbeat", "fast", "shorts"],
        "Fast upbeat pulse for punchy Shorts pacing.",
    ),
    "mystrical_happy.wav": (
        "08_energetic_quirky_and_retro", "mystical_happy.wav",
        ["happy", "playful", "magical", "bright"],
        "Playful whimsical upbeat mood.",
    ),
    "Experimental electronic, starts with a comedic.wav": (
        "08_energetic_quirky_and_retro", "quirky_experimental_electronic.wav",
        ["quirky", "comedic", "experimental", "playful"],
        "Quirky playful electronic piece with comedic opening character.",
    ),
}

# ── SFX Studio Category Mapping (filename -> (suite_folder, semantic_cues, tags)) ──

SFX_SUITE_MAP: Dict[str, Tuple[str, List[str], List[str]]] = {
    # 01: Transitions & Whooshes
    "whoosh_1.wav": ("01_transitions_whooshes", ["whoosh_soft", "transition_whip"], ["crisp", "fast", "clean"]),

    # 02: UI Clicks & Pops
    "pop_multiple.wav": ("02_ui_clicks_pops", ["card_pop", "cascade"], ["staggered", "multi_pop"]),
    "ding.wav": ("02_ui_clicks_pops", ["data_reveal", "highlight"], ["bell", "clean", "confirmation"]),
    "dialogue_box.wav": ("02_ui_clicks_pops", ["card_pop", "popup"], ["modal", "dialogue"]),
    "typing_data.wav": ("02_ui_clicks_pops", ["ui_click", "counter_tick"], ["digital", "data", "clean"]),
    "cluster_points.wav": ("02_ui_clicks_pops", ["counter_tick", "data_reveal"], ["scatter", "points", "graph"]),

    # 03: Writing, Charts & Data
    "keyboard_typing_1.wav": ("03_writing_and_charts", ["typing"], ["mechanical", "code"]),
    "keyboard_typing_2.wav": ("03_writing_and_charts", ["typing"], ["typing", "burst"]),

    # 04: Science, Scanners & Sparkles
    "scifi_scanner.wav": ("04_science_scanners_sparkles", ["hologram_scan", "brain_scan"], ["scanner", "hologram", "telemetry"]),

    # 05: Impacts & Risers
    "earth_cracking.wav": ("05_impacts_and_risers", ["collapse", "dramatic"], ["crack", "heavy", "cinematic"]),

    # 07: Ambience & Drones
    "drone_mystery.wav": ("07_ambience_drones", ["ambience_bed"], ["mystery", "drone", "math"]),

    # 08: Ambience Nature
    "ocean_waves.wav": ("08_ambience_nature", ["ambience_nature"], ["ocean", "waves"]),
    "rain_gentle.wav": ("08_ambience_nature", ["ambience_nature"], ["rain", "calm"]),
    "thunderstorm_heavy.wav": ("08_ambience_nature", ["ambience_nature"], ["storm", "thunder"]),
    "wind_grass.wav": ("08_ambience_nature", ["ambience_nature"], ["wind", "open_air"]),
    "rolling_thunder.wav": ("08_ambience_nature", ["ambience_nature"], ["thunder", "rumble"]),
}


def _slugify(name: str) -> str:
    stem = Path(name).stem.lower().replace("&", "_and_")
    out = []
    for ch in stem:
        out.append(ch if ch.isalnum() else "_")
    cleaned = "_".join(part for part in "".join(out).split("_") if part)
    return cleaned + Path(name).suffix.lower()


def _analyze_music_file(path: Path) -> Dict[str, Any]:
    y, sr = sf.read(str(path), dtype="float32")
    mono = y.mean(axis=1) if y.ndim == 2 else y
    dur = len(mono) / float(sr) if sr else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if len(mono) else 0.0
    rms_db = round(20.0 * math.log10(max(rms, 1e-7)), 2)
    pk = float(np.max(np.abs(mono))) if len(mono) else 0.0
    pk_db = round(20.0 * math.log10(max(pk, 1e-7)), 2)
    cent = float(np.mean(librosa.feature.spectral_centroid(y=mono, sr=sr))) if len(mono) > 2048 else 0.0
    tempo, _ = librosa.beat.beat_track(y=mono, sr=sr) if len(mono) > sr * 2 else (0.0, None)
    bpm = round(float(np.atleast_1d(tempo)[0]), 1)

    S = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    tot = float(np.sum(S ** 2)) + 1e-12
    low_ratio = round(float(np.sum(S[freqs < 250] ** 2)) / tot, 3)
    vox_ratio = round(float(np.sum(S[(freqs >= 1000) & (freqs <= 4000)] ** 2)) / tot, 3)
    hi_ratio = round(float(np.sum(S[freqs > 4000] ** 2)) / tot, 3)

    # Energy-based recommendation: tracks with low voice-band clash sit clean behind speech
    energy_score = 1 if cent < 1300 else (2 if cent < 2100 else (3 if cent < 3100 else 4))
    head_half = mono[: max(1, sr // 2)]
    tail_half = mono[-max(1, sr // 2) :]
    head_rms_db = round(20.0 * math.log10(max(float(np.sqrt(np.mean(head_half ** 2))), 1e-7)), 2)
    tail_rms_db = round(20.0 * math.log10(max(float(np.sqrt(np.mean(tail_half ** 2))), 1e-7)), 2)

    return {
        "duration_s": round(dur, 3),
        "sample_rate": int(sr),
        "channels": 2 if (y.ndim == 2 and y.shape[1] >= 2) else 1,
        "bpm": bpm,
        "spectral_centroid_hz": round(cent, 1),
        "low_energy_ratio": low_ratio,
        "voice_band_ratio_1_4khz": vox_ratio,
        "high_energy_ratio": hi_ratio,
        "rms_db": rms_db,
        "peak_db": pk_db,
        "head_rms_db": head_rms_db,
        "tail_rms_db": tail_rms_db,
        "energy_tier": energy_score,
        "has_vocals": False,
        "voice_safe": bool(vox_ratio <= 0.12),
    }


def _infer_sfx_style_tier(filename: str, tags: List[str]) -> str:
    """Distinguishes realistic documentary/motion SFX from retro 8-bit game bleeps or comedic foley."""
    fn = filename.lower()
    if any(k in fn for k in ("goat", "cow", "trombone", "surprised_face", "game_surprised")):
        return "comedic_foley"
    if any(k in fn for k in ("sfx_game_", "ui_game_", "ui_text_retro", "level_complete", "game_angry_buzzer")) or "retro" in tags:
        return "retro_arcade"
    return "realistic_studio"


def _analyze_sfx_file(path: Path) -> Dict[str, Any]:
    y, sr = sf.read(str(path), dtype="float32")
    mono = y.mean(axis=1) if y.ndim == 2 else y
    dur = len(mono) / float(sr) if sr else 0.0
    pk = float(np.max(np.abs(mono))) if len(mono) else 0.0
    thr = max(pk * 0.03, 10.0 ** (-48.0 / 20.0))
    idx = np.where(np.abs(mono) >= thr)[0]
    a0 = float(idx[0] / sr) if len(idx) else 0.0
    a1 = float(idx[-1] / sr) if len(idx) else dur
    act = mono[idx[0] : idx[-1] + 1] if len(idx) else mono
    act_rms_db = round(20.0 * math.log10(max(float(np.sqrt(np.mean(act ** 2))), 1e-7)), 2)
    pk_db = round(20.0 * math.log10(max(pk, 1e-7)), 2)

    # Locate loudest 50ms transient center so duration-trimmed slices never miss the peak
    win = max(1, int(0.05 * sr)) if sr else 1
    if len(mono) > win:
        rms_env = np.sqrt(np.convolve(mono ** 2, np.ones(win, dtype=np.float32) / float(win), mode="same"))
        peak_onset_s = round(float(np.argmax(rms_env) / sr), 3)
    else:
        peak_onset_s = 0.0

    # Trim dead pre-roll > 40ms cleanly; keep 10ms pre-roll margin so attacks aren't clipped
    clip_start_s = round(max(0.0, a0 - 0.010), 3) if a0 > 0.04 else 0.0
    # Normalize perceived SFX impact toward -18.0 dB RMS (gentle clamp to avoid boosting noisy tails)
    gain_offset_db = round(max(-12.0, min(8.0, -18.0 - act_rms_db)), 2)

    return {
        "duration_s": round(dur, 3),
        "sample_rate": int(sr),
        "channels": 2 if (y.ndim == 2 and y.shape[1] >= 2) else 1,
        "active_start_s": round(a0, 3),
        "active_end_s": round(a1, 3),
        "active_duration_s": round(max(0.0, a1 - a0), 3),
        "peak_onset_s": peak_onset_s,
        "active_rms_db": act_rms_db,
        "peak_db": pk_db,
        "recommended_clip_start_s": clip_start_s,
        "recommended_gain_offset_db": gain_offset_db,
    }


def _find_music_meta(rel_or_name: str, suite_hint: Optional[str]) -> Tuple[str, str, List[str], str]:
    base = Path(rel_or_name).name
    if base in MUSIC_SUITE_MAP:
        return MUSIC_SUITE_MAP[base]
    for src, meta in MUSIC_SUITE_MAP.items():
        if meta[1].lower() == base.lower():
            return meta
    suite = suite_hint or "09_uncategorized"
    return (suite, _slugify(base), ["custom", suite], "Custom imported background music track.")


STUDIO_PREFIX_MAP: Tuple[Tuple[str, str, List[str], List[str]], ...] = (
    ("whoosh_velvet", "01_transitions_whooshes", ["whoosh_soft", "transition_whip", "transition_fade"], ["studio", "velvet", "air", "smooth"]),
    ("whip_air", "01_transitions_whooshes", ["whoosh_soft", "whip_fast", "transition_whip"], ["studio", "whip", "crisp", "fast"]),
    ("zoom_focus", "01_transitions_whooshes", ["transition_zoom", "zoom_swoosh", "whoosh_soft"], ["studio", "optical", "zoom", "camera"]),
    ("reverse_breath", "01_transitions_whooshes", ["riser_subtle", "transition_zoom"], ["studio", "reverse", "breath"]),
    ("card_slide", "01_transitions_whooshes", ["transition_slide", "card_slide"], ["studio", "paper", "slide"]),
    ("felt_pop", "02_ui_clicks_pops", ["card_pop", "popup"], ["studio", "matte", "felt", "warm"]),
    ("glass_tap", "02_ui_clicks_pops", ["ui_click", "action"], ["studio", "glass", "minimal", "tactile"]),
    ("pill_snap", "02_ui_clicks_pops", ["card_pop", "popup", "ui_click"], ["studio", "pill", "snap", "crisp"]),
    ("highlight_sweep", "02_ui_clicks_pops", ["ui_click", "highlight"], ["studio", "highlight", "brush"]),
    ("pin_tick", "03_writing_and_charts", ["counter_tick", "token_reveal"], ["studio", "precision", "pin", "tick"]),
    ("bar_rise", "03_writing_and_charts", ["data_reveal", "bar_rise"], ["studio", "bar_chart", "ascending", "swell"]),
    ("curve_draw", "03_writing_and_charts", ["data_reveal", "graph_trace"], ["studio", "curve", "chalk", "smooth"]),
    ("chalk_stylus", "03_writing_and_charts", ["pencil_write", "chalk_write"], ["studio", "stylus", "chalk", "write"]),
    ("equation_lock", "03_writing_and_charts", ["data_reveal", "spark_reveal"], ["studio", "formula", "warm", "resolve"]),
    ("hologram_pulse", "04_science_scanners_sparkles", ["hologram_scan", "brain_scan"], ["studio", "hologram", "warm", "neuro"]),
    ("optical_loupe", "04_science_scanners_sparkles", ["hologram_scan", "optical_focus"], ["studio", "lens", "focus", "optics"]),
    ("synapse_spark", "04_science_scanners_sparkles", ["sparkle", "neural_impulse"], ["studio", "synapse", "delicate", "science"]),
    ("particle_dust", "04_science_scanners_sparkles", ["sparkle", "physics_burst"], ["studio", "crystal", "dust", "organic"]),
    ("sub_bloom", "05_impacts_and_risers", ["logo_land", "bass_drop", "transition_zoom"], ["studio", "sub", "warm", "deep"]),
    ("tension_pulse", "05_impacts_and_risers", ["tension_hit", "logo_land"], ["studio", "tension", "paradox"]),
    ("riser_clean", "05_impacts_and_risers", ["riser_subtle", "buildup"], ["studio", "riser", "clean", "air"]),
    ("curiosity_pluck", "04_science_scanners_sparkles", ["data_reveal", "curiosity"], ["studio", "emotion", "curiosity", "marimba"]),
    ("paradox_hollow", "06_alerts_and_errors", ["error_buzz", "paradox_contrast"], ["studio", "emotion", "paradox", "muted"]),
    ("clarity_resolve", "04_science_scanners_sparkles", ["data_reveal", "resolution"], ["studio", "emotion", "clarity", "warm"]),
    ("page_turn", "09_foley_and_gamified", ["foley_paper", "transition_slide"], ["studio", "foley", "paper", "book"]),
    ("camera_shutter", "09_foley_and_gamified", ["ui_click", "optical_focus"], ["studio", "foley", "shutter", "real"]),
    ("room_air", "07_ambience_drones", ["ambience_bed"], ["studio", "room_tone", "warm", "subtle"]),
)


def _find_sfx_meta(filename: str, suite_hint: Optional[str]) -> Tuple[str, List[str], List[str], bool]:
    if filename in SFX_SUITE_MAP:
        suite, cues, tags = SFX_SUITE_MAP[filename]
        return (suite, cues, tags, False)
    low = filename.lower()
    for prefix, suite, cues, tags in STUDIO_PREFIX_MAP:
        if low.startswith(prefix):
            return (suite, cues, tags, True)
    suite = suite_hint or "09_foley_and_gamified"
    return (suite, ["custom_sfx"], [suite], False)


def organize_and_catalog() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 1. Organize & catalog background_music/
    music_files = sorted(p for p in MUSIC_DIR.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    music_entries: List[Dict[str, Any]] = []
    for p in music_files:
        parent_suite = p.parent.name if p.parent != MUSIC_DIR else None
        suite, clean_name, tags, desc = _find_music_meta(p.name, parent_suite)
        dest = MUSIC_DIR / suite / clean_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if p.resolve() != dest.resolve():
            shutil.move(str(p), str(dest))
            p = dest
        metrics = _analyze_music_file(p)
        rel_path = p.relative_to(MUSIC_DIR).as_posix()
        music_entries.append({
            "id": p.stem,
            "suite": suite,
            "file": rel_path,
            "tags": tags,
            "description": desc,
            **metrics,
        })

    music_catalog = {
        "version": 1,
        "root": "background_music",
        "track_count": len(music_entries),
        "suites": sorted({e["suite"] for e in music_entries}),
        "tracks": sorted(music_entries, key=lambda x: (x["suite"], x["id"])),
    }
    (MUSIC_DIR / "catalog.json").write_text(json.dumps(music_catalog, indent=2), encoding="utf-8")

    # 2. Organize & catalog sound_effects/ (preserving clean filenames for backwards compatibility)
    sfx_files = sorted(p for p in SFX_DIR.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    sfx_entries: List[Dict[str, Any]] = []
    for p in sfx_files:
        parent_suite = p.parent.name if p.parent != SFX_DIR else None
        suite, cues, tags, is_curated = _find_sfx_meta(p.name, parent_suite)
        dest = SFX_DIR / suite / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if p.resolve() != dest.resolve():
            shutil.move(str(p), str(dest))
            p = dest
        metrics = _analyze_sfx_file(p)
        rel_path = p.relative_to(SFX_DIR).as_posix()
        sfx_entries.append({
            "id": p.stem,
            "filename": p.name,
            "suite": suite,
            "style_tier": _infer_sfx_style_tier(p.name, tags),
            "curated": is_curated,
            "file": rel_path,
            "cues": cues,
            "tags": tags,
            **metrics,
        })

    sfx_catalog = {
        "version": 1,
        "root": "sound_effects",
        "sfx_count": len(sfx_entries),
        "suites": sorted({e["suite"] for e in sfx_entries}),
        "items": sorted(sfx_entries, key=lambda x: (x["suite"], x["filename"].lower())),
    }
    (SFX_DIR / "catalog.json").write_text(json.dumps(sfx_catalog, indent=2), encoding="utf-8")
    return music_catalog, sfx_catalog


if __name__ == "__main__":
    m_cat, s_cat = organize_and_catalog()
    print(f"Organized Music: {m_cat['track_count']} tracks across {len(m_cat['suites'])} suites -> {MUSIC_DIR / 'catalog.json'}")
    print(f"Organized SFX  : {s_cat['sfx_count']} clips across {len(s_cat['suites'])} suites -> {SFX_DIR / 'catalog.json'}")
