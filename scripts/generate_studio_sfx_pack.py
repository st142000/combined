"""
Studio SFX Library Generator (`eleven_text_to_sound_v3`).

Generates dry, realistic motion-design & documentary foley SFX across curated
studio families using ElevenLabs Sound Effects (`eleven_text_to_sound_v3`, 48 kHz
uncompressed WAV), saving directly into `sound_effects/<suite>/` and refreshing
`sound_effects/catalog.json`.

Usage:
  python scripts/generate_studio_sfx_pack.py --dry-run --mode core
  python scripts/generate_studio_sfx_pack.py --mode core
  python scripts/generate_studio_sfx_pack.py --mode full
  python scripts/generate_studio_sfx_pack.py --family ui data science
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import requests
from dotenv import load_dotenv
from pydub import AudioSegment

ROOT_DIR = Path(__file__).resolve().parent.parent
SFX_DIR = ROOT_DIR / "sound_effects"
TARGET_SR = 48000
SFX_MODEL_ID = "eleven_text_to_sound_v3"
SFX_OUTPUT_FORMAT = "wav_48000"


@dataclass(frozen=True)
class SFXRecipe:
    prefix: str
    family: str
    suite: str
    duration_s: float
    prompt_influence: float
    prompt: str
    core: bool = True
    loop: bool = False


# Carefully engineered dry studio prompts covering animation + emotion families
STUDIO_RECIPES: List[SFXRecipe] = [
    # 1. Transitions & Camera Motion
    SFXRecipe(
        prefix="whoosh_velvet", family="transitions", suite="01_transitions_whooshes",
        duration_s=0.8, prompt_influence=0.75, core=True,
        prompt="Ultra clean velvet fabric air whoosh motion transition, soft matte minimalist Apple keynote aesthetic, warm low breeze, dry studio recording, no music, no metallic noise",
    ),
    SFXRecipe(
        prefix="whip_air", family="transitions", suite="01_transitions_whooshes",
        duration_s=0.6, prompt_influence=0.80, core=True,
        prompt="Snappy fast subtle camera whip pan air swoosh, organic clean wind brush, modern documentary editing transition, dry studio foley, no harsh sibilance, no music",
    ),
    SFXRecipe(
        prefix="zoom_focus", family="transitions", suite="01_transitions_whooshes",
        duration_s=0.9, prompt_influence=0.75, core=True,
        prompt="Warm damped mechanical camera focus glide, soft low velvet lens barrel turn settling cleanly to silence, close studio foley, zero high frequency hiss",
    ),
    SFXRecipe(
        prefix="reverse_breath", family="transitions", suite="01_transitions_whooshes",
        duration_s=0.7, prompt_influence=0.75, core=False,
        prompt="Smooth gentle reverse felt-piano chord swell rising softly into silence, clean silky studio motion transition",
    ),
    SFXRecipe(
        prefix="card_slide", family="transitions", suite="01_transitions_whooshes",
        duration_s=0.6, prompt_influence=0.80, core=False,
        prompt="Smooth heavy cardstock paper gliding cleanly across a matte wooden desk, crisp tactile graphic panel slide, close mic dry studio foley",
    ),

    # 2. Matte UI & Typography
    SFXRecipe(
        prefix="felt_pop", family="ui", suite="02_ui_clicks_pops",
        duration_s=0.5, prompt_influence=0.82, core=True,
        prompt="Single muted wool felt UI card pop, warm subtle hollow wooden thumb pop, modern premium motion graphics, dry studio foley, zero reverb, no 8-bit beep",
    ),
    SFXRecipe(
        prefix="glass_tap", family="ui", suite="02_ui_clicks_pops",
        duration_s=0.5, prompt_influence=0.80, core=True,
        prompt="Delicate crisp single fingernail tap on a clear wine glass rim, bright airy ceramic pointer click decaying cleanly to silence, dry studio foley",
    ),
    SFXRecipe(
        prefix="pill_snap", family="ui", suite="02_ui_clicks_pops",
        duration_s=0.5, prompt_influence=0.82, core=True,
        prompt="Single crisp tight walnut wood toggle click, clean precision mechanical switch detent, close mic dry studio",
    ),
    SFXRecipe(
        prefix="highlight_sweep", family="ui", suite="02_ui_clicks_pops",
        duration_s=0.7, prompt_influence=0.75, core=False,
        prompt="Soft clean satin ribbon brushing gently over smooth felt, subtle warm short motion sweep, delicate dry studio foley",
    ),

    # 3. Data, Graphs & Math
    SFXRecipe(
        prefix="pin_tick", family="data", suite="03_writing_and_charts",
        duration_s=0.5, prompt_influence=0.82, core=True,
        prompt="Single crisp dry wooden drumstick rim click, bright short acoustic woodblock tap, clean short decay, close mic dry studio",
    ),
    SFXRecipe(
        prefix="bar_rise", family="data", suite="03_writing_and_charts",
        duration_s=1.6, prompt_influence=0.72, core=True,
        prompt="Gentle warm felt marimba glissando ascending smoothly over one second and fading naturally to silence, calm documentary data reveal, no harsh synth",
    ),
    SFXRecipe(
        prefix="curve_draw", family="data", suite="03_writing_and_charts",
        duration_s=1.4, prompt_influence=0.74, core=True,
        prompt="Smooth warm acoustic vibraphone soft mallet glissando rising gently in pitch, silky fluid data curve reveal, clean dry studio",
    ),
    SFXRecipe(
        prefix="chalk_stylus", family="data", suite="03_writing_and_charts",
        duration_s=0.7, prompt_influence=0.80, core=False,
        prompt="Short crisp chalk tick stroke on slate chalkboard, natural dry classroom recording, minimal",
    ),
    SFXRecipe(
        prefix="equation_lock", family="data", suite="03_writing_and_charts",
        duration_s=0.9, prompt_influence=0.75, core=False,
        prompt="Warm understated felt marimba harmonic single note softly locking into place, clean modern science explainer reveal, dry studio",
    ),

    # 4. 3D, Science & Optics
    SFXRecipe(
        prefix="hologram_pulse", family="science", suite="04_science_scanners_sparkles",
        duration_s=2.2, prompt_influence=0.80, core=True,
        prompt="Pure clean glowing crystal tuning fork harmonic tone pulsing softly twice, serene quiet minimalist sci-fi MRI interface, smooth warm sine resonance",
    ),
    SFXRecipe(
        prefix="optical_loupe", family="science", suite="04_science_scanners_sparkles",
        duration_s=0.8, prompt_influence=0.78, core=True,
        prompt="Smooth mechanical brass camera aperture ring turning quietly with one soft warm wooden click and clean silence, realistic close foley",
    ),
    SFXRecipe(
        prefix="synapse_spark", family="science", suite="04_science_scanners_sparkles",
        duration_s=0.7, prompt_influence=0.78, core=False,
        prompt="Single crisp bright water droplet on tuned glass cup with subtle high kalimba harmonic ping, clean dry studio",
    ),

    # 5. Particles & Light
    SFXRecipe(
        prefix="particle_dust", family="particles", suite="04_science_scanners_sparkles",
        duration_s=1.0, prompt_influence=0.80, core=True,
        prompt="Delicate quick ascending arpeggio of five tiny soft high kalimba and music box notes fluttering lightly like glowing firefly dots, clean acoustic close mic",
    ),

    # 6. Impacts & Tension / Emotion
    SFXRecipe(
        prefix="sub_bloom", family="impacts", suite="05_impacts_and_risers",
        duration_s=0.9, prompt_influence=0.78, core=True,
        prompt="Warm smooth deep cinema sub-bass bloom thump with soft damped felt attack, clean high-budget documentary chapter reveal, no harsh distortion",
    ),
    SFXRecipe(
        prefix="tension_pulse", family="emotion", suite="05_impacts_and_risers",
        duration_s=1.0, prompt_influence=0.75, core=False,
        prompt="Restrained moody muted cello pizzicato thump with low dark room breath for a tension or contrast reveal, subtle cinematic documentary punctuation",
    ),
    SFXRecipe(
        prefix="riser_clean", family="impacts", suite="05_impacts_and_risers",
        duration_s=1.3, prompt_influence=0.75, core=False,
        prompt="Smooth silky reverse brushed air swell rising gently to a crisp stop, understated modern video editing riser, no loud static noise",
    ),
    SFXRecipe(
        prefix="curiosity_pluck", family="emotion", suite="04_science_scanners_sparkles",
        duration_s=0.9, prompt_influence=0.78, core=True,
        prompt="Soft inquisitive muted felt kalimba single harmonic pluck, warm intellectual curiosity accent for explainer hook, clean dry studio recording",
    ),
    SFXRecipe(
        prefix="paradox_hollow", family="emotion", suite="06_alerts_and_errors",
        duration_s=0.8, prompt_influence=0.78, core=True,
        prompt="Subtle ironic muted hollow bamboo knock and low warm thud signaling a cognitive blind spot or error contrast, refined documentary UI, no harsh game buzzer",
    ),
    SFXRecipe(
        prefix="clarity_resolve", family="emotion", suite="04_science_scanners_sparkles",
        duration_s=1.2, prompt_influence=0.75, core=True,
        prompt="Warm understated glass bowl and soft felt piano fifth harmonic blooming cleanly for an uplifting takeaway insight, modern studio documentary, dry tail",
    ),

    # 7. Tactile Foley & Studio Atmos
    SFXRecipe(
        prefix="page_turn", family="foley", suite="09_foley_and_gamified",
        duration_s=0.7, prompt_influence=0.82, core=False,
        prompt="Crisp clean single hardcover book page turn, natural warm studio library foley recording, close mic",
    ),
    SFXRecipe(
        prefix="camera_shutter", family="foley", suite="09_foley_and_gamified",
        duration_s=0.5, prompt_influence=0.85, core=False,
        prompt="Crisp damped mechanical Leica film camera shutter click, authentic tactile foley",
    ),
    SFXRecipe(
        prefix="room_air", family="atmos", suite="07_ambience_drones",
        duration_s=3.5, prompt_influence=0.70, core=False, loop=True,
        prompt="Soft quiet warm ambient acoustic felt piano low drone pad at subtle low volume, serene still documentary studio bed",
    ),
]


def _write_clean_wav(audio_bytes: bytes, dest: Path, *, loop: bool = False) -> None:
    """Normalizes WAV/MP3 response bytes cleanly to 48 kHz 16-bit stereo WAV at -2 dBFS."""
    fmt = "wav" if audio_bytes[:4] == b"RIFF" else "mp3"
    seg = AudioSegment.from_file(io.BytesIO(audio_bytes), format=fmt)
    seg = seg.set_frame_rate(TARGET_SR).set_channels(2).set_sample_width(2)
    arr = np.frombuffer(seg.raw_data, dtype=np.int16).astype(np.float32) / 32768.0
    if len(arr) % 2 != 0:
        arr = arr[:-1]
    stereo = arr.reshape(-1, 2)
    stereo = stereo - np.mean(stereo, axis=0, keepdims=True)

    n = len(stereo)
    fi = min(n // 4, int(0.008 * TARGET_SR))
    # Prevent abrupt cut-off tails on non-looping SFX if tail energy remains audible
    tail_probe = stereo[-min(n, int(0.08 * TARGET_SR)):]
    tail_rms = float(np.sqrt(np.mean(tail_probe ** 2))) if len(tail_probe) else 0.0
    fo_ms = 0.14 if (not loop and tail_rms > 0.015) else 0.012
    fo = min(n // 3, int(fo_ms * TARGET_SR))
    if fi > 1:
        stereo[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fo > 1:
        u = np.linspace(0.0, np.pi, fo, dtype=np.float32)[:, None]
        stereo[-fo:] *= 0.5 * (1.0 + np.cos(u))

    pk = float(np.max(np.abs(stereo))) if n else 0.0
    if pk > 1e-6:
        stereo = stereo * (0.79 / pk)  # ~-2.0 dBFS headroom

    pcm = np.clip(stereo * 32767.0, -32767.0, 32767.0).astype("<i2")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate realistic studio SFX library (zero-disk-secret)")
    parser.add_argument("--mode", choices=("core", "full"), default="core", help="'core' (~32 clips, 2 variants) or 'full' (3 variants across all families)")
    parser.add_argument("--variants", type=int, default=0, help="Override variants per recipe (default: 2 for core, 3 for full)")
    parser.add_argument("--family", nargs="*", default=None, help="Optional subset of families (e.g. ui data transitions science emotion)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files even if already present on disk")
    parser.add_argument("--dry-run", action="store_true", help="Print generation plan without calling API or requesting key")
    args = parser.parse_args(argv)

    variants = args.variants if args.variants > 0 else (2 if args.mode == "core" else 3)
    selected = [
        r for r in STUDIO_RECIPES
        if (args.mode == "full" or r.core)
        and (not args.family or r.family in set(args.family))
    ]

    plan = []
    for r in selected:
        for v_idx in range(1, variants + 1):
            dest = SFX_DIR / r.suite / f"{r.prefix}_{v_idx}.wav"
            if dest.exists() and not args.overwrite:
                continue
            plan.append((r, v_idx, dest))

    total_possible = len(selected) * variants
    print(f"Mode={args.mode} | Recipes={len(selected)} | Variants={variants} | Total={total_possible} | To generate={len(plan)}")
    if args.dry_run:
        for r, v_idx, dest in plan:
            print(f"  [DRY-RUN] {dest.relative_to(ROOT_DIR)} ({r.duration_s}s) <- {r.prompt[:72]}...")
        return 0

    if not plan:
        print("All target SFX files already exist. Refreshing catalog...")
        sys.path.insert(0, str(ROOT_DIR))
        from scripts.catalog_audio_library import organize_and_catalog
        organize_and_catalog()
        return 0

    load_dotenv(ROOT_DIR / ".env")
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        print("Missing ELEVENLABS_API_KEY in environment / .env.")
        return 1

    # Prefer official ElevenLabs Python SDK (`from elevenlabs import ElevenLabs`), fallback to HTTPS REST
    sdk_client = None
    try:
        from elevenlabs import ElevenLabs
        sdk_client = ElevenLabs()
        print("Backend: elevenlabs Python SDK (SFX v3)")
    except ImportError:
        print("Backend: direct HTTPS REST (SFX v3, wav_48000)")

    url = f"https://api.elevenlabs.io/v1/sound-generation?output_format={SFX_OUTPUT_FORMAT}"
    headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
    del api_key

    generated = 0
    for idx, (r, v_idx, dest) in enumerate(plan, start=1):
        print(f"[{idx}/{len(plan)}] Generating {dest.relative_to(ROOT_DIR)} ({r.duration_s}s)...")
        try:
            if sdk_client is not None:
                kwargs = {
                    "text": r.prompt,
                    "model_id": SFX_MODEL_ID,
                    "duration_seconds": r.duration_s,
                    "prompt_influence": r.prompt_influence,
                    "output_format": SFX_OUTPUT_FORMAT,
                }
                if r.loop:
                    kwargs["loop"] = True
                chunks = sdk_client.text_to_sound_effects.convert(**kwargs)
                audio_bytes = b"".join(chunks)
            else:
                payload = {
                    "text": r.prompt,
                    "model_id": SFX_MODEL_ID,
                    "duration_seconds": r.duration_s,
                    "prompt_influence": r.prompt_influence,
                }
                if r.loop:
                    payload["loop"] = True
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
                if not resp.ok:
                    detail = resp.text[:400].strip()
                    print(f"  HTTP {resp.status_code}: {detail}")
                    if resp.status_code in (401, 402, 403):
                        print("Stopping early due to auth/billing/permission error.")
                        break
                    continue
                audio_bytes = resp.content
            _write_clean_wav(audio_bytes, dest, loop=r.loop)
            generated += 1
        except Exception as exc:
            print(f"  FAILED ({dest.name}): {exc}")
            msg = str(exc)
            if any(code in msg for code in ("401", "402", "403", "unauthorized", "quota")):
                print("Stopping early due to auth/quota error.")
                break

    headers.clear()

    if generated > 0:
        print(f"\nGenerated {generated} studio WAVs. Refreshing sound_effects/catalog.json...")
        sys.path.insert(0, str(ROOT_DIR))
        from scripts.catalog_audio_library import organize_and_catalog
        _, s_cat = organize_and_catalog()
        print(f"Catalog updated: {s_cat['sfx_count']} SFX clips across {len(s_cat['suites'])} suites.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
