"""
engine/agents/delivery_packager.py
Phase 7 — Multi-Format Client Delivery Packager (`--deliver-all`) & Non-Destructive Overrides.

Produces the complete 8-format deliverable package in one command:
  1. ``deliverables/main_4k.mp4``       — Master 16:9 video (4K production or dev tier)
  2. ``deliverables/shorts_9x16.mp4``   — Vertical 9:16 Reels/TikTok/Shorts cut
  3. ``deliverables/master_alpha.mov``  — Apple ProRes 4444 10-bit Alpha overlay
  4. ``deliverables/edit.fcpxml``       — Final Cut Pro XML v1.9 timeline (DaVinci/Premiere)
  5. ``deliverables/review.html``       — Standalone HTML5 client review + annotation portal
  6. ``deliverables/slides.pptx``       — Brand-matched executive presentation deck
  7. ``deliverables/brief.pdf``         — Executive stakeholder summary PDF
  8. ``deliverables/animation.lottie``  — Compliant dotLottie vector badge archive

Also supports extended non-destructive overrides & closing the feedback loop from
``client_notes.json`` (text replacement, color swap, font size ±10% nudge,
visibility toggle, timing offset ±0.5s).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.agents.spec_compiler import (
    compile_document_spec,
    compile_lottie_spec,
    compile_presentation_spec,
    parse_spec_data,
)
from engine.agents.video_compiler import (
    CompiledBeatInfo,
    assemble_video_project,
    compile_video_spec,
)
from engine.core.surface import Surface
from engine.media.web_player import export_video_to_review_html
from engine.scene.project import ContinuousStoryboardScene

__all__ = [
    "DeliveryPackageResult",
    "LayoutOverrides",
    "apply_client_notes_to_spec",
    "apply_overrides_to_spec",
    "deliver_all",
    "export_fcpxml",
]


# ── Non-Destructive Overrides ────────────────────────────────────────────────

@dataclass
class LayoutOverrides:
    """
    Extended non-destructive override container (Phase 7):
      - text_replacements : {beat_id_or_global: {slot_or_old: new_text}}
      - color_swaps       : {token_or_hex: new_hex_or_rgb}
      - font_scale_nudge  : delta multiplier clamped to [-0.10, +0.10]
      - visibility        : {beat_id: bool}
      - timing_offsets_s  : {beat_id: delta_s} clamped to [-0.5, +0.5]
    """

    text_replacements: Dict[str, Dict[str, str]] = field(default_factory=dict)
    color_swaps: Dict[str, Any] = field(default_factory=dict)
    font_scale_nudge: float = 0.0
    visibility: Dict[str, bool] = field(default_factory=dict)
    timing_offsets_s: Dict[str, float] = field(default_factory=dict)

    def save(self, path: Union[str, os.PathLike]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "LayoutOverrides":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)


def _normalize_color_token(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 6:
            return [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return [int(val[0]), int(val[1]), int(val[2])]
    return val


def apply_overrides_to_spec(
    spec: Dict[str, Any],
    overrides: Union[LayoutOverrides, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Applies extended non-destructive ``LayoutOverrides`` cleanly onto a deep copy
    of ``spec`` without modifying source templates or original YAML files.
    """
    if isinstance(overrides, dict):
        overrides = LayoutOverrides(**overrides)

    out = copy.deepcopy(spec)
    beats = out.get("beats") or []

    # 1. Color swaps -> palette_overrides
    if overrides.color_swaps:
        pal_ov = dict(out.get("palette_overrides") or {})
        for k, v in overrides.color_swaps.items():
            key = "ACCENT" if str(k).startswith("#") else str(k).upper()
            pal_ov[key] = _normalize_color_token(v)
        out["palette_overrides"] = pal_ov

    # 2. Per-beat visibility, text replacements, timing offsets, font scale nudge
    nudge = max(-0.10, min(0.10, float(overrides.font_scale_nudge)))
    filtered_beats: List[Dict[str, Any]] = []

    global_repls = overrides.text_replacements.get("global", {})

    for idx, beat in enumerate(beats):
        bid = str(beat.get("id") or f"beat_{idx + 1}")
        if bid in overrides.visibility and not bool(overrides.visibility[bid]):
            continue  # Hidden beat toggled off non-destructively

        # Text slot or global string replacements
        text_dict = dict(beat.get("text") or {})
        for old_s, new_s in global_repls.items():
            for slot, cur_val in text_dict.items():
                if isinstance(cur_val, str) and old_s in cur_val:
                    text_dict[slot] = cur_val.replace(old_s, new_s)
        for slot, new_val in overrides.text_replacements.get(bid, {}).items():
            if slot in text_dict or not text_dict:
                text_dict[slot] = new_val
            else:
                # Allow literal substring replacement across slots when slot isn't key
                replaced = False
                for k_slot, cur_val in text_dict.items():
                    if isinstance(cur_val, str) and slot in cur_val:
                        text_dict[k_slot] = cur_val.replace(slot, new_val)
                        replaced = True
                if not replaced:
                    text_dict[slot] = new_val
        beat["text"] = text_dict

        # Timing offset (±0.5 s)
        if bid in overrides.timing_offsets_s:
            delta_s = max(-0.5, min(0.5, float(overrides.timing_offsets_s[bid])))
            if beat.get("anchor"):
                beat["lead_sec"] = round(float(beat.get("lead_sec", 0.0)) - delta_s, 3)
            elif beat.get("start_s") is not None:
                beat["start_s"] = max(0.0, round(float(beat["start_s"]) + delta_s, 3))
            elif beat.get("duration_s") is not None:
                beat["duration_s"] = max(0.3, round(float(beat["duration_s"]) + delta_s, 3))

        # Font nudge (±10%)
        if abs(nudge) > 1e-4:
            ext = dict(beat.get("extras") or {})
            if "font_size" in ext and isinstance(ext["font_size"], (int, float)):
                ext["font_size"] = int(round(ext["font_size"] * (1.0 + nudge)))
            ext["font_scale"] = round(1.0 + nudge, 3)
            beat["extras"] = ext

        filtered_beats.append(beat)

    out["beats"] = filtered_beats
    return out


def apply_client_notes_to_spec(
    spec: Union[Dict[str, Any], str, os.PathLike],
    client_notes_or_path: Union[Dict[str, Any], str, os.PathLike],
    save_overrides_path: Optional[Union[str, os.PathLike]] = None,
) -> Tuple[Dict[str, Any], LayoutOverrides, List[str]]:
    """
    Parses exported ``client_notes.json`` feedback from the HTML review portal
    into ``LayoutOverrides`` and returns ``(updated_spec, overrides, notes_applied)``.

    Recognizes both structured note payloads (`override` dict) and natural directives:
      - ``replace 'old' with 'new'`` / ``change headline to '...'``
      - ``swap color #rrggbb`` / ``use #rrggbb``
      - ``hide`` / ``remove beat``
      - ``shift +0.3s`` / ``offset -0.2s``
      - ``bigger font`` / ``smaller font``
    """
    spec_dict = parse_spec_data(str(spec) if isinstance(spec, Path) else spec)
    if isinstance(client_notes_or_path, (str, os.PathLike)):
        with open(client_notes_or_path, "r", encoding="utf-8") as fh:
            notes_doc = json.load(fh)
    else:
        notes_doc = dict(client_notes_or_path)

    overrides = LayoutOverrides()
    applied_log: List[str] = []

    beats = spec_dict.get("beats") or []
    fps = int(spec_dict.get("fps", 30))

    for note in notes_doc.get("notes", []):
        txt = str(note.get("text", "")).strip()
        bid = note.get("beat_id")
        if not bid and note.get("frame") is not None and beats:
            # Map frame onto beat sequentially when beat_id omitted
            f_target = int(note["frame"])
            cursor = 0
            for idx, b in enumerate(beats):
                d = int(b.get("duration_frames") or round(float(b.get("duration_s", 3.0)) * fps))
                if cursor <= f_target < cursor + d:
                    bid = str(b.get("id") or f"beat_{idx + 1}")
                    break
                cursor += d
        target_bid = str(bid or (beats[0].get("id", "beat_1") if beats else "global"))

        # Structured override payload if present
        ov_payload = note.get("override")
        if isinstance(ov_payload, dict):
            if "text" in ov_payload and isinstance(ov_payload["text"], dict):
                overrides.text_replacements.setdefault(target_bid, {}).update(ov_payload["text"])
                applied_log.append(f"Updated text on '{target_bid}'")
            if "color" in ov_payload:
                overrides.color_swaps["ACCENT"] = ov_payload["color"]
                applied_log.append(f"Swapped accent color -> {ov_payload['color']}")
            if "visible" in ov_payload:
                overrides.visibility[target_bid] = bool(ov_payload["visible"])
                applied_log.append(f"Set '{target_bid}' visibility={ov_payload['visible']}")
            if "timing_offset_s" in ov_payload:
                overrides.timing_offsets_s[target_bid] = float(ov_payload["timing_offset_s"])
                applied_log.append(f"Shifted '{target_bid}' timing by {ov_payload['timing_offset_s']}s")
            continue

        # Parse natural review comments cleanly (allow compound directives in one note)
        m_rep = re.search(r"(?:replace|change)\s+['\"]([^'\"]+)['\"]\s+(?:with|to)\s+['\"]([^'\"]+)['\"]", txt, re.I)
        if m_rep:
            overrides.text_replacements.setdefault("global", {})[m_rep.group(1)] = m_rep.group(2)
            applied_log.append(f"Replaced '{m_rep.group(1)}' -> '{m_rep.group(2)}'")

        m_slot = re.search(r"(?:set|change)\s+(headline|subline|title|subtitle|cta|caption|label)\s+to\s+['\"]([^'\"]+)['\"]", txt, re.I)
        if m_slot:
            overrides.text_replacements.setdefault(target_bid, {})[m_slot.group(1).lower()] = m_slot.group(2)
            applied_log.append(f"Set {target_bid}.{m_slot.group(1).lower()} -> '{m_slot.group(2)}'")

        m_hex = re.search(r"(#[0-9a-fA-F]{6})", txt)
        if m_hex:
            overrides.color_swaps["ACCENT"] = m_hex.group(1)
            applied_log.append(f"Color swap ACCENT -> {m_hex.group(1)}")

        m_shift = re.search(r"([+-]?\d+(?:\.\d+)?)\s*s\b", txt)
        if m_shift and any(k in txt.lower() for k in ("shift", "offset", "delay", "earlier", "later")):
            overrides.timing_offsets_s[target_bid] = max(-0.5, min(0.5, float(m_shift.group(1))))
            applied_log.append(f"Timing offset {target_bid}: {overrides.timing_offsets_s[target_bid]:+.2f}s")

        if any(k in txt.lower() for k in ("hide beat", "remove beat", "hide this")):
            overrides.visibility[target_bid] = False
            applied_log.append(f"Hidden beat '{target_bid}'")

        if any(k in txt.lower() for k in ("bigger font", "larger text", "increase font")):
            overrides.font_scale_nudge = 0.10
            applied_log.append("Nudged font scale +10%")
        elif any(k in txt.lower() for k in ("smaller font", "smaller text", "decrease font")):
            overrides.font_scale_nudge = -0.10
            applied_log.append("Nudged font scale -10%")

    if save_overrides_path:
        overrides.save(save_overrides_path)

    updated_spec = apply_overrides_to_spec(spec_dict, overrides)
    return updated_spec, overrides, applied_log


# ── FCPXML v1.9 Exporter ─────────────────────────────────────────────────────

def export_fcpxml(
    beat_infos: List[CompiledBeatInfo],
    title: str,
    fps: int,
    width: int,
    height: int,
    main_video_path: Union[str, os.PathLike],
    output_path: Union[str, os.PathLike],
    audio_path: Optional[Union[str, os.PathLike]] = None,
) -> str:
    """
    Writes a Final Cut Pro XML v1.9 timeline file (``edit.fcpxml``) compatible with
    DaVinci Resolve, Final Cut Pro, and Adobe Premiere Pro.
    """
    total_frames = max(
        1,
        max((b.start_frame + b.duration_frames for b in beat_infos), default=fps),
    )

    def _rat(frames: int) -> str:
        return f"{int(frames)}/{int(fps)}s"

    root = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{height}p{fps}",
        frameDuration=f"1/{fps}s",
        width=str(width),
        height=str(height),
    )
    ET.SubElement(
        resources,
        "asset",
        id="r2",
        name=Path(main_video_path).name,
        src=Path(main_video_path).resolve().as_uri(),
        start="0s",
        duration=_rat(total_frames),
        hasVideo="1",
        hasAudio="1" if audio_path else "0",
        format="r1",
    )
    if audio_path and os.path.exists(str(audio_path)):
        ET.SubElement(
            resources,
            "asset",
            id="r3",
            name=Path(audio_path).name,
            src=Path(audio_path).resolve().as_uri(),
            start="0s",
            duration=_rat(total_frames),
            hasVideo="0",
            hasAudio="1",
        )

    lib = ET.SubElement(root, "library")
    ev = ET.SubElement(lib, "event", name=title)
    proj = ET.SubElement(ev, "project", name=title)
    seq = ET.SubElement(proj, "sequence", format="r1", duration=_rat(total_frames), tcStart="0s")
    spine = ET.SubElement(seq, "spine")

    clip = ET.SubElement(
        spine,
        "asset-clip",
        name=title,
        ref="r2",
        offset="0s",
        duration=_rat(total_frames),
        start="0s",
        format="r1",
    )
    for b in beat_infos:
        ET.SubElement(
            clip,
            "marker",
            start=_rat(b.start_frame),
            duration=f"1/{fps}s",
            value=f"{b.beat_id} ({b.block_name})",
        )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    xml_body = ET.tostring(root, encoding="unicode")
    out_p.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body, encoding="utf-8")
    return str(out_p.resolve())


# ── Multi-Format Deliverable Packager (--deliver-all) ────────────────────────

@dataclass
class DeliveryPackageResult:
    """Manifest returned by `deliver_all()` tracking all 8 client deliverables."""

    client: str
    project: str
    deliverables_dir: str
    main_mp4: str
    shorts_mp4: str
    alpha_mov: str
    fcpxml: str
    review_html: str
    slides_pptx: str
    brief_pdf: str
    animation_lottie: str
    manifest_json: str

    def all_files(self) -> Dict[str, str]:
        return {
            "main_mp4": self.main_mp4,
            "shorts_mp4": self.shorts_mp4,
            "alpha_mov": self.alpha_mov,
            "fcpxml": self.fcpxml,
            "review_html": self.review_html,
            "slides_pptx": self.slides_pptx,
            "brief_pdf": self.brief_pdf,
            "animation_lottie": self.animation_lottie,
        }


def _render_prores_alpha(spec: Dict[str, Any], out_mov: Path) -> str:
    """
    Renders the video storyboard onto a transparent RGBA surface and pipes frames
    directly into Apple ProRes 4444 (10-bit alpha `yuva444p10le`) `.mov`.
    """
    alpha_spec = copy.deepcopy(spec)
    alpha_spec["palette_overrides"] = {
        **(alpha_spec.get("palette_overrides") or {}),
    }
    project, _ = assemble_video_project(alpha_spec, output_path=str(out_mov))
    w = int(project.kwargs.get("width", 1920))
    h = int(project.kwargs.get("height", 1080))

    storyboard = ContinuousStoryboardScene(
        scenes=project.scenes,
        fps=project.fps,
        transitions=project.transitions,
        transition_duration=project.transition_duration,
        width=w,
        height=h,
        quality="best",
        preset=project.kwargs.get("preset", "fast"),
        export_alpha=True,
    )
    # Switch storyboard & child backgrounds to transparent clear (0, 0, 0, 0)
    storyboard.screen = Surface(w, h, transparent=True)
    storyboard.screen.scene = storyboard
    storyboard.canvas = storyboard.screen.canvas
    for inst in storyboard.scene_instances:
        inst.bg_color = (0, 0, 0, 0)
        inst.export_alpha = True

    out_mov.parent.mkdir(parents=True, exist_ok=True)
    storyboard.render(str(out_mov))
    return str(out_mov.resolve())


def _build_deck_and_brief_specs(spec: Dict[str, Any], client: str, title: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Synthesizes clean presentation and PDF brief specs directly from the video's beats."""
    beats = spec.get("beats") or []
    slides: List[Dict[str, Any]] = [
        {
            "type": "title",
            "title": title,
            "subtitle": f"Client Production Deliverable Summary — {client.upper()}",
        }
    ]
    doc_blocks: List[Dict[str, Any]] = [
        {
            "type": "abstract",
            "text": f"Executive production brief and beat-by-beat visual script for '{title}' ({client}).",
        },
        {"type": "heading", "text": "1. Storyboard & Beat Structure", "level": 1},
    ]

    bullets: List[str] = []
    for idx, b in enumerate(beats):
        bid = str(b.get("id") or f"Beat {idx + 1}")
        text_map = b.get("text") or {}
        headline = text_map.get("headline") or text_map.get("title") or text_map.get("label") or text_map.get("stat") or b.get("block", "")
        sub = text_map.get("subline") or text_map.get("body") or text_map.get("caption") or ""
        bullets.append(f"{bid} ({b.get('block', '')}): {headline}")
        doc_blocks.append({
            "type": "paragraph",
            "text": f"[{idx + 1}. {bid} — {b.get('block', '')}] {headline}" + (f" — {sub}" if sub else ""),
        })

    slides.append({
        "type": "slide",
        "title": "Storyboard Beat Sequence",
        "bullets": bullets[:6] or ["Production complete"],
    })
    slides.append({
        "type": "metrics",
        "title": "Deliverable Specifications",
        "metrics": [
            {"value": str(len(beats)), "label": "Visual Beats"},
            {"value": "4K + 9:16", "label": "Video Masters"},
            {"value": "ProRes 4444", "label": "Alpha Overlay"},
        ],
    })

    deck_spec = {
        "deliverable": "presentation",
        "title": title,
        "subtitle": f"{client.upper()} Video Package",
        "theme": "midnight",
        "format": "pptx",
        "slides": slides,
    }
    doc_spec = {
        "deliverable": "document",
        "title": f"{title} — Executive Brief",
        "author": f"{client.upper()} Production Pipeline",
        "theme": "dark",
        "paper": "a4",
        "blocks": doc_blocks,
    }
    return deck_spec, doc_spec


def deliver_all(
    spec_or_path: Union[Dict[str, Any], str, os.PathLike],
    client: str = "gridnum",
    project: str = "launch",
    deliverables_dir: Optional[Union[str, os.PathLike]] = None,
    fast_dev: bool = False,
) -> DeliveryPackageResult:
    """
    Executes the end-to-end 8-format `--deliver-all` pipeline:
      1. `main_4k.mp4` (or 480p when `fast_dev=True`)
      2. `shorts_9x16.mp4` (9:16 vertical cut)
      3. `master_alpha.mov` (ProRes 4444 alpha transparency)
      4. `edit.fcpxml` (FCPXML v1.9 timeline)
      5. `review.html` (interactive review portal + client_notes.json exporter)
      6. `slides.pptx` (executive PowerPoint deck)
      7. `brief.pdf` (executive PDF brief)
      8. `animation.lottie` (brand micro-animation dotLottie archive)
    """
    base_spec = parse_spec_data(str(spec_or_path) if isinstance(spec_or_path, Path) else spec_or_path)
    title = str(base_spec.get("title") or project.replace("_", " ").title())
    client_slug = str(base_spec.get("client") or client)

    out_dir = Path(deliverables_dir) if deliverables_dir else (Path("outputs") / client_slug / project / "deliverables")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Format selection (production defaults to 4K + 9:16 Reels; fast_dev uses fast 480p presets)
    main_fmt = base_spec.get("format") if fast_dev else base_spec.get("format", "16x9_4k")
    if fast_dev:
        main_fmt = "16x9_480p"
    shorts_fmt = "9x16_480p" if fast_dev else "9x16_reels"
    alpha_fmt = "16x9_480p" if fast_dev else main_fmt
    render_preset = "ultrafast" if fast_dev else base_spec.get("preset", "fast")

    # 1. Main 16:9 MP4
    main_spec = copy.deepcopy(base_spec)
    main_spec["client"] = client_slug
    main_spec["format"] = main_fmt
    main_spec["preset"] = render_preset
    _, beat_infos = assemble_video_project(main_spec, output_path=str(out_dir / "main_4k.mp4"))
    main_mp4 = compile_video_spec(main_spec, output_path=str(out_dir / "main_4k.mp4"))

    # 2. 9:16 Vertical Shorts MP4
    shorts_spec = copy.deepcopy(main_spec)
    shorts_spec["format"] = shorts_fmt
    shorts_mp4 = compile_video_spec(shorts_spec, output_path=str(out_dir / "shorts_9x16.mp4"))

    # 3. ProRes 4444 Alpha MOV
    alpha_spec = copy.deepcopy(main_spec)
    alpha_spec["format"] = alpha_fmt
    alpha_mov = _render_prores_alpha(alpha_spec, out_dir / "master_alpha.mov")

    # 4. FCPXML v1.9 Edit Timeline
    from engine.agents.video_compiler import resolve_video_format
    mw, mh = resolve_video_format(main_fmt)
    fps = int(main_spec.get("fps", 30))
    fcpxml_path = export_fcpxml(
        beat_infos=beat_infos,
        title=title,
        fps=fps,
        width=mw,
        height=mh,
        main_video_path=main_mp4,
        output_path=out_dir / "edit.fcpxml",
        audio_path=main_spec.get("audio"),
    )

    # 5. Self-Contained HTML5 Client Review Portal
    review_html = export_video_to_review_html(
        video_path=main_mp4,
        output_html=str(out_dir / "review.html"),
        title=f"{title} — Client Review",
        brand_name=client_slug.upper(),
        theme="obsidian",
        narration_timeline_path=main_spec.get("narration"),
        beat_infos=beat_infos,
    )

    # 6 & 7. Branded PPTX Deck & Executive PDF Brief
    deck_spec, doc_spec = _build_deck_and_brief_specs(main_spec, client_slug, title)
    slides_pptx = compile_presentation_spec(deck_spec, output_path=str(out_dir / "slides.pptx"))
    brief_pdf = compile_document_spec(doc_spec, output_path=str(out_dir / "brief.pdf"))

    # 8. dotLottie Archive
    lottie_path = compile_lottie_spec(
        {"deliverable": "lottie", "template": "pulse_ring_badge", "size": 300, "dotlottie": True},
        output_path=str(out_dir / "animation.lottie"),
    )

    manifest_p = out_dir / "delivery_manifest.json"
    result = DeliveryPackageResult(
        client=client_slug,
        project=project,
        deliverables_dir=str(out_dir.resolve()),
        main_mp4=main_mp4,
        shorts_mp4=shorts_mp4,
        alpha_mov=alpha_mov,
        fcpxml=fcpxml_path,
        review_html=review_html,
        slides_pptx=slides_pptx,
        brief_pdf=brief_pdf,
        animation_lottie=lottie_path,
        manifest_json=str(manifest_p.resolve()),
    )
    manifest_p.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


# ── CLI Entry Point ──────────────────────────────────────────────────────────

def _main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Client Review & Multi-Format Delivery Packager")
    parser.add_argument("spec", help="Path to video_spec.yaml/.json")
    parser.add_argument("--deliver-all", action="store_true", help="Produce all 8 client & production deliverables")
    parser.add_argument("--client", default="gridnum", help="Client slug (default: gridnum)")
    parser.add_argument("--project", default="launch", help="Project slug (default: launch)")
    parser.add_argument("--out-dir", default=None, help="Override deliverables output directory")
    parser.add_argument("--fast-dev", action="store_true", help="Use fast 480p presets instead of 4K for rapid verification")
    parser.add_argument("--apply-notes", default=None, help="Optional client_notes.json to apply non-destructive overrides first")
    args = parser.parse_args()

    spec_data = parse_spec_data(args.spec)
    if args.apply_notes:
        spec_data, _, log = apply_client_notes_to_spec(spec_data, args.apply_notes)
        for line in log:
            print(f"[Override] {line}")

    if args.deliver_all:
        res = deliver_all(
            spec_data,
            client=args.client,
            project=args.project,
            deliverables_dir=args.out_dir,
            fast_dev=args.fast_dev,
        )
        print("\n=== ALL 8 DELIVERABLES READY ===")
        for k, v in res.all_files().items():
            sz_kb = os.path.getsize(v) / 1024.0 if os.path.exists(v) else 0.0
            print(f"  ✓ {k:<18} -> {v} ({sz_kb:.1f} KB)")
    else:
        out_mp4 = compile_video_spec(spec_data)
        print(f"Rendered: {out_mp4}")


if __name__ == "__main__":
    _main()
