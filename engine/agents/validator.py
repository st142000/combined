"""
Google Skia Engine — Headless Validator & Self-Healing Spec Runner.
Validates declarative asset specs against deliverable schemas, verifies structural invariants,
and generates structured repair feedback for autonomous AI agent pair programming.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import yaml
except ImportError:
    yaml = None

try:
    import typst
except ImportError:
    typst = None

from engine.agents.spec_compiler import compile_spec, detect_deliverable_type

__all__ = [
    "CompilationResult",
    "VALID_CAROUSEL_SLIDE_TYPES",
    "VALID_DOC_BLOCK_TYPES",
    "VALID_GRAPHIC_ELEMENT_TYPES",
    "VALID_LOTTIE_TEMPLATES",
    "VALID_SLIDE_TYPES",
    "ValidationResult",
    "main",
    "validate_and_compile",
    "validate_spec",
]

_PARSE_ERRORS: Tuple[type, ...] = (OSError, json.JSONDecodeError, ValueError, TypeError) + (
    (yaml.YAMLError,) if yaml is not None else ()
)
_COMPILE_ERRORS: Tuple[type, ...] = (
    ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, json.JSONDecodeError
) + ((typst.TypstError,) if typst is not None else ())


@dataclass
class ValidationResult:
    """Encapsulates the pre-flight structural validation of a declarative spec."""

    is_valid: bool
    deliverable: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes validation status, errors, and warnings to a plain dictionary."""
        return {
            "is_valid": self.is_valid,
            "deliverable": self.deliverable,
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def format_markdown(self) -> str:
        """Formats the validation result as a structured Markdown report."""
        lines = []
        status = "PASSED" if self.is_valid else "FAILED"
        lines.append(f"### Spec Validation Report: {self.deliverable.upper()} [{status}]")
        if self.errors:
            lines.append("\n**Errors (Must be resolved before compilation):**")
            lines.extend(f"- ❌ {err}" for err in self.errors)
        if self.warnings:
            lines.append("\n**Warnings (Recommended improvements):**")
            lines.extend(f"- ⚠️ {warn}" for warn in self.warnings)
        if self.is_valid and not self.warnings:
            lines.append("\n- All structural invariants and schema constraints satisfied.")
        return "\n".join(lines)


@dataclass
class CompilationResult:
    """Encapsulates the final compilation outcome and autonomous agent repair feedback."""

    success: bool
    output_path: Optional[str] = None
    deliverable: str = "unknown"
    validation: Optional[ValidationResult] = None
    error_message: Optional[str] = None
    repair_suggestion: Optional[str] = None

    def format_feedback(self) -> str:
        """
        Formats an autonomous agent repair block.
        Can be injected directly into an LLM agent prompt for zero-shot self-healing.
        """
        if self.success:
            return f"✅ SUCCESS: Compiled {self.deliverable.upper()} asset to: {self.output_path}"

        lines = [
            f"❌ AGENT REPAIR REQUIRED: Compilation Failed for {self.deliverable.upper()}",
            "═" * 70,
        ]
        if self.validation and not self.validation.is_valid:
            lines.append("Structural Validation Failures:")
            lines.extend(f"  • {err}" for err in self.validation.errors)
            lines.append("")
        if self.error_message:
            lines.append("Runtime Compilation Error:")
            lines.append(f"  {self.error_message.strip()}")
            lines.append("")
        if self.repair_suggestion:
            lines.append("Suggested Autonomous Repair Patch:")
            lines.extend(["```json", self.repair_suggestion.strip(), "```"])
        lines.append("═" * 70)
        return "\n".join(lines)


VALID_SLIDE_TYPES = {
    "title", "slide", "split", "code", "metrics", "kpis",
    "comparison", "timeline", "roadmap", "table", "quote",
    "section", "section_header", "process", "flow", "team", "faq", "qa",
}

VALID_DOC_BLOCK_TYPES = {
    "abstract", "kpis", "kpi_cards", "metrics", "heading", "header",
    "paragraph", "text", "quote", "math", "code", "key_value", "specs",
    "columns", "timeline", "roadmap", "checklist", "table", "data_table",
    "callout", "pagebreak", "page_break", "figure", "image", "svg",
}

VALID_CAROUSEL_SLIDE_TYPES = {
    "cover", "content", "split", "quote", "checklist", "cta",
}

VALID_GRAPHIC_ELEMENT_TYPES = {
    "badge", "headline", "formula", "macos_window", "terminal",
    "stat_card", "kpi", "curved_arrow", "arrow", "emphasis_ring",
    "ring", "circle_callout", "versus_badge", "vs_badge",
    "phone_mockup", "phone", "laptop_mockup", "laptop",
    "browser_frame", "browser",
}

VALID_LOTTIE_TEMPLATES = {
    "success_checkmark", "loading_spinner", "pulse_ring_badge", "warning_attention",
}

_DELIV_ALIASES = {
    "deck": "presentation", "powerpoint": "presentation", "pptx": "presentation",
    "whitepaper": "document", "report": "document", "pdf": "document",
    "social_carousel": "carousel", "linkedin": "carousel",
    "thumbnail": "graphic", "banner": "graphic", "social": "graphic",
    "animation": "lottie", "micro_animation": "lottie",
    "mp4": "video", "film": "video", "reel": "video", "short": "video",
}


def _validate_presentation(spec: Dict[str, Any], errors: List[str], warnings: List[str]) -> None:
    """Validates presentation slide list and per-slide structural fields."""
    slides = spec.get("slides")
    if not slides or not isinstance(slides, list):
        errors.append("Presentation spec must contain a non-empty 'slides' array.")
        return
    for idx, s in enumerate(slides):
        if not isinstance(s, dict):
            errors.append(f"Slide #{idx + 1} must be an object.")
            continue
        stype = s.get("type", "").lower()
        if not stype:
            errors.append(f"Slide #{idx + 1} missing required 'type' field.")
        elif stype not in VALID_SLIDE_TYPES:
            errors.append(f"Slide #{idx + 1} has unrecognized type '{stype}'. Supported: {sorted(VALID_SLIDE_TYPES)}")
        if stype in ("metrics", "kpis") and not s.get("metrics") and not s.get("kpis"):
            warnings.append(f"Slide #{idx + 1} ('{stype}') contains no metric cards.")
        elif stype == "table" and (not s.get("headers") or not s.get("rows")):
            errors.append(f"Slide #{idx + 1} ('table') must contain both 'headers' and 'rows'.")


def _validate_document(spec: Dict[str, Any], errors: List[str], _warnings: List[str]) -> None:
    """Validates document blocks list and required block-specific attributes."""
    blocks = spec.get("blocks")
    if not blocks or not isinstance(blocks, list):
        errors.append("Document spec must contain a non-empty 'blocks' array.")
        return
    for idx, b in enumerate(blocks):
        if not isinstance(b, dict):
            errors.append(f"Block #{idx + 1} must be an object.")
            continue
        btype = b.get("type", "").lower()
        if not btype:
            errors.append(f"Block #{idx + 1} missing required 'type' field.")
        elif btype not in VALID_DOC_BLOCK_TYPES:
            errors.append(f"Block #{idx + 1} has unrecognized type '{btype}'. Supported: {sorted(VALID_DOC_BLOCK_TYPES)}")
        if btype == "math" and not b.get("equation") and not b.get("math"):
            errors.append(f"Block #{idx + 1} ('math') missing 'equation' expression.")
        elif btype == "table" and (not b.get("headers") or not b.get("rows")):
            errors.append(f"Block #{idx + 1} ('table') must contain both 'headers' and 'rows'.")


def _validate_carousel(spec: Dict[str, Any], errors: List[str], warnings: List[str]) -> None:
    """Validates social carousel preset and slide deck sequence."""
    slides = spec.get("slides")
    preset = spec.get("preset", "linkedin_portrait").lower()
    if preset not in ("linkedin_portrait", "instagram_portrait", "square"):
        warnings.append(f"Preset '{preset}' unrecognized. Defaulting to 'linkedin_portrait'.")
    if not slides or not isinstance(slides, list):
        errors.append("Carousel spec must contain a non-empty 'slides' array.")
        return
    stypes = []
    for idx, s in enumerate(slides):
        if not isinstance(s, dict):
            errors.append(f"Carousel slide #{idx + 1} must be an object.")
            continue
        stype = s.get("type", "").lower()
        stypes.append(stype)
        if not stype:
            errors.append(f"Carousel slide #{idx + 1} missing required 'type' field.")
        elif stype not in VALID_CAROUSEL_SLIDE_TYPES:
            errors.append(
                f"Carousel slide #{idx + 1} has unrecognized type '{stype}'. "
                f"Supported: {sorted(VALID_CAROUSEL_SLIDE_TYPES)}"
            )
    if "cover" not in stypes:
        warnings.append("Carousel has no 'cover' slide. A strong hook cover slide is recommended for high CTR.")
    if "cta" not in stypes:
        warnings.append("Carousel has no 'cta' slide. A clear conversion slide is recommended.")


def _validate_graphic(spec: Dict[str, Any], errors: List[str], warnings: List[str]) -> None:
    """Validates graphic canvas presets, background, and element entries."""
    elements = spec.get("elements", [])
    if not elements and not spec.get("background") and not spec.get("preset"):
        errors.append("Graphic spec must define at least one of 'preset', 'background', or 'elements'.")
    elif not elements:
        warnings.append("Graphic spec has no 'elements' array; rendering background preset only.")
    for idx, el in enumerate(elements):
        if not isinstance(el, dict):
            errors.append(f"Element #{idx + 1} must be an object.")
            continue
        etype = el.get("type", "").lower()
        if not etype:
            errors.append(f"Element #{idx + 1} missing required 'type' field.")
        elif etype not in VALID_GRAPHIC_ELEMENT_TYPES:
            errors.append(
                f"Element #{idx + 1} has unrecognized type '{etype}'. "
                f"Supported: {sorted(VALID_GRAPHIC_ELEMENT_TYPES)}"
            )


def _validate_lottie(spec: Dict[str, Any], errors: List[str], _warnings: List[str]) -> None:
    """Validates Lottie template name or explicit layers array."""
    tmpl = spec.get("template")
    if not tmpl and not spec.get("layers"):
        errors.append("Lottie spec must specify either a curated 'template' name or a 'layers' array.")
    elif tmpl and tmpl.lower() not in VALID_LOTTIE_TEMPLATES:
        errors.append(f"Lottie template '{tmpl}' unrecognized. Supported: {sorted(VALID_LOTTIE_TEMPLATES)}")


def _validate_video(spec: Dict[str, Any], errors: List[str], warnings: List[str]) -> None:
    """Validates video beats, registered block names, format presets, and narration/audio paths."""
    from engine.agents.video_compiler import VIDEO_FORMAT_PRESETS
    from engine.blocks import list_blocks

    fmt = spec.get("format")
    if fmt is not None:
        key = str(fmt).strip().lower().replace("-", "_")
        if key not in VIDEO_FORMAT_PRESETS:
            errors.append(
                f"Video format '{fmt}' unrecognized. Supported: {sorted(VIDEO_FORMAT_PRESETS.keys())}"
            )

    narration_path = spec.get("narration")
    if narration_path and not os.path.exists(str(narration_path)):
        errors.append(f"Video spec references missing narration timeline: {narration_path}")

    audio_path = spec.get("audio")
    if audio_path and not os.path.exists(str(audio_path)):
        errors.append(f"Video spec references missing audio track: {audio_path}")

    beats = spec.get("beats")
    if not beats or not isinstance(beats, list):
        errors.append("Video spec must contain a non-empty 'beats' array.")
        return

    registered_names = {b["name"] for b in list_blocks()}
    for idx, beat in enumerate(beats):
        if not isinstance(beat, dict):
            errors.append(f"Beat #{idx + 1} must be an object.")
            continue
        block_name = beat.get("block")
        if not block_name:
            errors.append(f"Beat #{idx + 1} missing required 'block' field.")
        elif str(block_name) not in registered_names:
            errors.append(
                f"Beat #{idx + 1} references unknown block '{block_name}'. "
                f"Registered blocks: {sorted(registered_names)}"
            )
        if beat.get("anchor") and not narration_path:
            warnings.append(
                f"Beat #{idx + 1} specifies anchor='{beat['anchor']}' without a 'narration' timeline path; "
                "sequential fallback timing will be used."
            )


_VALIDATORS: Dict[str, Callable[[Dict[str, Any], List[str], List[str]], None]] = {
    "presentation": _validate_presentation,
    "document": _validate_document,
    "carousel": _validate_carousel,
    "graphic": _validate_graphic,
    "lottie": _validate_lottie,
    "video": _validate_video,
}


def validate_spec(spec: Dict[str, Any]) -> ValidationResult:
    """Validates a declarative asset specification against the custom engine's architectural contracts."""
    errors: List[str] = []
    warnings: List[str] = []
    deliv = spec.get("deliverable") or detect_deliverable_type(spec)
    deliv = _DELIV_ALIASES.get(str(deliv).lower().strip(), str(deliv).lower().strip())
    validator = _VALIDATORS.get(deliv)
    if validator is None:
        errors.append(
            "Unable to determine deliverable type for spec. Explicitly set 'deliverable': "
            "'video' | 'presentation' | 'document' | 'carousel' | 'graphic' | 'lottie'."
        )
    else:
        validator(spec, errors, warnings)
    return ValidationResult(is_valid=(len(errors) == 0), deliverable=deliv, errors=errors, warnings=warnings)


def _ingest_spec(spec_or_path: Union[str, Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[CompilationResult]]:
    """Loads JSON/YAML specs from disk when ``spec_or_path`` is a file path string."""
    if not isinstance(spec_or_path, str):
        return spec_or_path, None
    if not os.path.exists(spec_or_path):
        return None, CompilationResult(
            success=False,
            deliverable="unknown",
            error_message=f"Spec file not found: {spec_or_path}",
            repair_suggestion=json.dumps({"error": "Spec file path does not exist"}, indent=2),
        )
    try:
        with open(spec_or_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if spec_or_path.endswith((".yaml", ".yml")):
            if yaml is None:
                return None, CompilationResult(
                    success=False,
                    deliverable="unknown",
                    error_message="YAML support requires 'pyyaml'. Please install it or use JSON.",
                )
            return yaml.safe_load(content), None
        return json.loads(content), None
    except _PARSE_ERRORS as exc:
        return None, CompilationResult(
            success=False,
            deliverable="unknown",
            error_message=f"JSON/YAML syntax error parsing spec: {exc}",
            repair_suggestion=json.dumps(
                {"fix": "Check for unclosed quotes, brackets, or trailing commas."}, indent=2
            ),
        )


def validate_and_compile(
    spec_or_path: Union[str, Dict[str, Any]],
    output_path: Optional[str] = None,
    strict: bool = False,
) -> CompilationResult:
    """Performs structural pre-flight validation and compilation with autonomous repair feedback."""
    spec, err_res = _ingest_spec(spec_or_path)
    if err_res is not None:
        return err_res
    val_res = validate_spec(spec)
    if not val_res.is_valid:
        return CompilationResult(
            success=False,
            deliverable=val_res.deliverable,
            validation=val_res,
            error_message="; ".join(val_res.errors),
            repair_suggestion=_generate_repair_patch(spec, val_res),
        )
    if strict and val_res.warnings:
        return CompilationResult(
            success=False,
            deliverable=val_res.deliverable,
            validation=val_res,
            error_message=f"Strict mode: {len(val_res.warnings)} warnings detected.",
            repair_suggestion=_generate_repair_patch(spec, val_res),
        )
    try:
        compiled_file = compile_spec(spec, output_path=output_path)
        return CompilationResult(
            success=True,
            output_path=compiled_file,
            deliverable=val_res.deliverable,
            validation=val_res,
        )
    except _COMPILE_ERRORS as exc:
        err_str = str(exc)
        return CompilationResult(
            success=False,
            deliverable=val_res.deliverable,
            validation=val_res,
            error_message=f"{type(exc).__name__}: {err_str}",
            repair_suggestion=_generate_runtime_repair_patch(spec, val_res.deliverable, err_str),
        )


def _generate_repair_patch(spec: Dict[str, Any], val_res: ValidationResult) -> str:
    """Generates an initial corrected draft of the spec resolving common validation errors."""
    patched = dict(spec)
    deliv = val_res.deliverable
    patched.setdefault("deliverable", deliv)
    defaults = {
        "presentation": ("slides", [
            {"type": "title", "title": patched.get("title", "Presentation Title"), "subtitle": "Executive Overview"},
            {"type": "slide", "title": "Key Objectives", "bullets": ["Objective 1", "Objective 2"]},
        ]),
        "document": ("blocks", [
            {"type": "abstract", "text": "Executive summary of the report."},
            {"type": "heading", "text": "1. Introduction", "level": 1},
            {"type": "paragraph", "text": "Detailed overview."},
        ]),
        "carousel": ("slides", [
            {"type": "cover", "headline": patched.get("title", "Key Insights"), "subtitle": "Swipe to learn →"},
            {"type": "content", "step": "01", "title": "Core Principle", "points": ["Insight 1", "Insight 2"]},
            {"type": "cta", "headline": "Follow for More"},
        ]),
        "graphic": ("elements", [
            {"type": "headline", "title": patched.get("title", "High CTR Title"), "pos": [80, 140], "size": 56},
        ]),
        "video": ("beats", [
            {
                "id": "hook",
                "block": "KineticHookTakeover",
                "duration_s": 3.0,
                "text": {"headline": patched.get("title", "What if your data could think?")},
            },
            {
                "id": "outro",
                "block": "SectionMarker",
                "duration_s": 3.0,
                "text": {"chapter": "Overview", "title": "Ready to Launch", "cta": "Start your free trial"},
            },
        ]),
    }
    if deliv in defaults:
        field_name, skeleton = defaults[deliv]
        patched.setdefault(field_name, skeleton)
    elif deliv == "lottie" and "template" not in patched and "layers" not in patched:
        patched.update({"template": "success_checkmark", "size": 300, "dotlottie": True})
    return json.dumps(patched, indent=2)


def _generate_runtime_repair_patch(_spec: Dict[str, Any], deliverable: str, error_msg: str) -> str:
    """Provides targeted advice and repaired spec structure for runtime errors."""
    return json.dumps({
        "deliverable": deliverable,
        "runtime_error": error_msg,
        "recommended_fix": (
            "Verify that all asset paths exist, math syntax contains valid symbols, "
            "and coordinate arrays match expectations."
        ),
    }, indent=2)


def main() -> None:
    """CLI entry point for validating or compiling declarative Skia asset specs."""
    parser = argparse.ArgumentParser(description="Headless Validator & Self-Healing Spec Runner")
    parser.add_argument("spec", help="Path to JSON or YAML spec file")
    parser.add_argument("-o", "--output", help="Optional output deliverable path", default=None)
    parser.add_argument("--strict", action="store_true", help="Fail on warnings")
    parser.add_argument("--validate-only", action="store_true", help="Only validate structure without compiling")
    parser.add_argument("--deliver-all", action="store_true", help="Package all 8 client & production deliverables")
    parser.add_argument("--client", default="gridnum", help="Client slug for --deliver-all")
    parser.add_argument("--project", default="launch", help="Project slug for --deliver-all")
    parser.add_argument("--fast-dev", action="store_true", help="Use fast 480p presets during --deliver-all")
    parser.add_argument("--apply-notes", default=None, help="Apply client_notes.json non-destructive overrides first")
    args = parser.parse_args()

    if args.deliver_all:
        from engine.agents.delivery_packager import apply_client_notes_to_spec, deliver_all
        spec_obj, err_res = _ingest_spec(args.spec)
        if err_res is not None:
            print(err_res.format_feedback())
            sys.exit(1)
        if args.apply_notes:
            spec_obj, _, log = apply_client_notes_to_spec(spec_obj, args.apply_notes)
            for item in log:
                print(f"[Override] {item}")
        pkg = deliver_all(
            spec_obj,
            client=args.client,
            project=args.project,
            deliverables_dir=args.output,
            fast_dev=args.fast_dev,
        )
        print(f"✅ DELIVERED ALL 8 FORMATS to: {pkg.deliverables_dir}")
        for k, v in pkg.all_files().items():
            print(f"  - {k}: {v}")
        sys.exit(0)

    if args.validate_only:
        spec, err_res = _ingest_spec(args.spec)
        if err_res is not None:
            print(err_res.format_feedback())
            sys.exit(1)
        val = validate_spec(spec)
        print(val.format_markdown())
        sys.exit(0 if val.is_valid else 1)

    res = validate_and_compile(args.spec, output_path=args.output, strict=args.strict)
    print(res.format_feedback())
    sys.exit(0 if res.success else 1)


if __name__ == "__main__":
    main()
