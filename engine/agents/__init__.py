"""
Google Skia Agentic Subsystem — AI Pairing & Declarative Spec Compilation.
Provides universal schema-driven asset generation for AI agents, CI/CD pipelines,
and automated creator platforms.
"""

from .spec_compiler import (
    compile_spec,
    compile_presentation_spec,
    compile_document_spec,
    compile_carousel_spec,
    compile_graphic_spec,
    compile_lottie_spec,
    compile_video_spec,
    detect_deliverable_type,
    parse_spec_data,
    DISPATCHER_MAP,
)
from .video_compiler import (
    assemble_video_project,
    load_client_palette,
    resolve_video_format,
    VIDEO_FORMAT_PRESETS,
    CompiledBeatInfo,
)

from .validator import (
    validate_spec,
    validate_and_compile,
    ValidationResult,
    CompilationResult,
)
from .qa_gate import (
    AST_VIOLATION_TYPES,
    QAFinding,
    QAReport,
    QAGate,
    auto_repair_spec,
    build_contact_sheet,
    compute_wcag_contrast,
    lint_directory_ast,
    lint_scene_ast,
    probe_spec_contrast,
    probe_video_motion_and_cuts,
    verify_audio_stream,
)
from .delivery_packager import (
    DeliveryPackageResult,
    LayoutOverrides,
    apply_client_notes_to_spec,
    apply_overrides_to_spec,
    deliver_all,
    export_fcpxml,
)

__all__ = [
    "compile_spec",
    "compile_presentation_spec",
    "compile_document_spec",
    "compile_carousel_spec",
    "compile_graphic_spec",
    "compile_lottie_spec",
    "compile_video_spec",
    "assemble_video_project",
    "load_client_palette",
    "resolve_video_format",
    "VIDEO_FORMAT_PRESETS",
    "CompiledBeatInfo",
    "parse_spec_data",
    "DISPATCHER_MAP",
    "validate_spec",
    "validate_and_compile",
    "ValidationResult",
    "CompilationResult",
    "AST_VIOLATION_TYPES",
    "QAFinding",
    "QAReport",
    "QAGate",
    "auto_repair_spec",
    "build_contact_sheet",
    "compute_wcag_contrast",
    "lint_directory_ast",
    "lint_scene_ast",
    "probe_spec_contrast",
    "probe_video_motion_and_cuts",
    "verify_audio_stream",
    "DeliveryPackageResult",
    "LayoutOverrides",
    "apply_client_notes_to_spec",
    "apply_overrides_to_spec",
    "deliver_all",
    "export_fcpxml",
]
