"""
engine/agents/qa_gate.py
Phase 7 — Automated 4-Stage Video QA Gate & Self-Healing Auto-Repair Loop.

Stages:
  1. AST Linter (< 1s): blocks font pre-scaling (`int(size * sc)`), double-scaled
     layout rects (`layout.rect(...) * sc`), stateful mutations inside `draw()`,
     unseeded `random.*`, hardcoded hex colors outside palette modules, and
     forbidden foreign engines (`pygame`, `manim`, `hyperframes`).
  2. 480p Motion, Contrast & Black-Frame Probe: detects > 1.5s static slides
     (< 0.5% pixel change), checks WCAG AA caption contrast (>= 4.5:1), and flags
     accidental > 95% black frames at cut boundaries (±5 frames).
  3. Contact Sheet Vision Review: extracts beat key frames + 3-frame transition
     strips into an annotated PNG contact sheet and prepares/runs the 5-point
     multimodal rubric.
  4. Audio Verification (`ffprobe` + `loudnorm`): verifies -14.0 LUFS ± 0.5,
     <= -1.5 dBTP, non-silent audio, and video/audio stream sync within 40 ms.

Auto-Repair Loop (max 3 attempts):
  Generates structured repair patches (e.g. lifting low-contrast caption tokens to
  WCAG AA levels via `palette_overrides`), re-renders, and re-gates before
  escalating to the user.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import skia

from engine.agents.spec_compiler import parse_spec_data
from engine.agents.video_compiler import (
    assemble_video_project,
    compile_video_spec,
    load_client_palette,
)
from engine.audio.sound_director import (
    BROADCAST_TARGET_LUFS,
    BROADCAST_TARGET_TP,
    measure_audio_loudness,
)

__all__ = [
    "AST_VIOLATION_TYPES",
    "QAFinding",
    "QAReport",
    "QAGate",
    "auto_repair_spec",
    "build_contact_sheet",
    "compute_wcag_contrast",
    "lift_color_to_contrast",
    "lint_directory_ast",
    "lint_scene_ast",
    "probe_spec_contrast",
    "probe_video_motion_and_cuts",
    "verify_audio_stream",
    "wcag_relative_luminance",
]

AST_VIOLATION_TYPES: Tuple[str, ...] = (
    "font_prescale",
    "layout_double_scale",
    "stateful_draw",
    "nondeterministic_random",
    "hardcoded_hex_color",
    "forbidden_foreign_engine",
    "disabled_3d_character",
    "panel_inside_canvas_zoom",
    "micro_motion_camera_drift_with_panels",
    "partial_text_symbol_color",
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
_SCALE_IDENT_NAMES = {"sc", "scale", "_scale", "dpi_scale"}
_FOREIGN_ENGINES = {"pygame", "manim", "hyperframes"}
_STATEFUL_DRAW_METHODS = {"draw", "update_frame"}

_VISION_RUBRIC_ITEMS: Tuple[str, ...] = (
    "Is the 60-30-10 spatial color balance maintained (60% tinted void, 30% structural surface, <=10% accent)?",
    "Is all headline and label text sharp and legible even at mobile width (simulated 375 px)?",
    "Are conceptual phrases grounded in cohesive studio typography (`Inter`/`Oswald` SDF pills + unified card transforms) rather than floating bare serif outline scribbles?",
    "Is there zero mouth/avatar vs. heading/diagram overlap in the first 2.5 seconds (and zero unrequested captions, labels, timestamp bars, or audio animations)?",
    "Do talking/anchoring characters keep camera eye contact while dynamically morphing brows, eyelids, and additive mouth expressions to match narration meaning?",
    "Is the opening hook frame visually arresting on frame 0 without slow fade-ins from black?",
    "Do inter-beat transitions feel motivated by the visual momentum rather than arbitrary cuts?",
)


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class QAFinding:
    """Single lint, motion, contrast, vision, or audio check finding."""

    stage: str              # "ast" | "probe" | "vision" | "audio"
    code: str               # e.g. "font_prescale", "static_slideshow_window", "contrast_low"
    severity: str           # "error" | "warning" | "info"
    message: str
    file_or_target: str = ""
    line: int = 0
    beat_id: Optional[str] = None
    repair_hint: str = ""
    patch: Optional[Dict[str, Any]] = None


@dataclass
class QAReport:
    """Aggregated report produced by QAGate across all 4 verification stages."""

    passed: bool
    stage_status: Dict[str, str] = field(default_factory=dict)  # "pass" | "fail" | "skipped"
    findings: List[QAFinding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    contact_sheet_path: Optional[str] = None
    vision_rubric_prompt: Optional[str] = None
    attempt: int = 1

    @property
    def errors(self) -> List[QAFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> List[QAFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    def save(self, path: Union[str, os.PathLike]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    def format_summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"=== QA Gate Report [{status}] (Attempt {self.attempt}) ==="]
        for k, v in self.stage_status.items():
            lines.append(f"  Stage [{k:<6}]: {v.upper()}")
        if self.errors:
            lines.append(f"\nErrors ({len(self.errors)}):")
            for err in self.errors:
                loc = f" ({err.file_or_target}:{err.line})" if err.line else (f" ({err.file_or_target})" if err.file_or_target else "")
                lines.append(f"  - [{err.stage}:{err.code}]{loc} {err.message}")
                if err.repair_hint:
                    lines.append(f"      Repair: {err.repair_hint}")
        if self.warnings:
            lines.append(f"\nWarnings ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"  - [{w.stage}:{w.code}] {w.message}")
        if self.contact_sheet_path:
            lines.append(f"\nContact sheet: {self.contact_sheet_path}")
        return "\n".join(lines)


# ── Stage 1: AST Linter ──────────────────────────────────────────────────────

def _expr_uses_scale_mul(node: ast.AST) -> bool:
    """Returns True if an AST subtree multiplies by a scaling identifier (`sc`, `self.scale`, etc.)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            for side in (sub.left, sub.right):
                if isinstance(side, ast.Name) and side.id in _SCALE_IDENT_NAMES:
                    return True
                if isinstance(side, ast.Attribute) and side.attr in _SCALE_IDENT_NAMES:
                    return True
    return False


def _expr_calls_layout_rect(node: ast.AST) -> bool:
    """Returns True if an AST subtree calls `.layout.rect(...)`."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "rect":
            val = sub.func.value
            if isinstance(val, ast.Attribute) and val.attr == "layout":
                return True
    return False


def _is_self_attr(node: ast.AST) -> Optional[str]:
    """Returns attribute name if `node` is `self.<attr>`, else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


_CHARACTER_IDENTITY_LOCK_ATTRS = frozenset({
    "glasses_color", "glasses_style", "glasses_scale", "glasses_width_scale", "glasses_height_scale",
    "skin_tone", "skin_color", "hair_color", "hair_color_rgb", "hair_style",
    "face_shape", "body_type",
})


class _SceneASTVisitor(ast.NodeVisitor):
    """AST walker enforcing all engine architectural contracts on scene/block files."""

    def __init__(self, file_path: str, source_lines: List[str], is_palette_file: bool) -> None:
        self.file_path = file_path
        self.source_lines = source_lines
        self.is_palette_file = is_palette_file
        self.findings: List[QAFinding] = []
        self.uses_random = False
        self.seeds_random = False
        self._first_random_line = 0
        self.uses_talking_rig = False
        self._first_talking_line = 0
        self.uses_dynamic_expression = False
        self.uses_studio_compositor = False
        self.uses_fixed_ui_panels = False
        self._micro_motion_drift_line = 0
        self._canvas_scale_stack: List[bool] = []
        self._formula_text_color_issues: List[Tuple[int, str, int]] = []
        self._in_draw_method = False

    def _add(self, code: str, line: int, message: str, hint: str = "", severity: str = "error") -> None:
        self.findings.append(
            QAFinding(
                stage="ast",
                code=code,
                severity=severity,
                message=message,
                file_or_target=self.file_path,
                line=line,
                repair_hint=hint,
            )
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0].lower()
            if root in _FOREIGN_ENGINES:
                self._add(
                    "forbidden_foreign_engine",
                    node.lineno,
                    f"Forbidden foreign engine import '{alias.name}'. Use native Google Skia + ModernGL engine only.",
                    "Remove foreign engine import and inherit from engine.scene.scene.GameScene.",
                )
            elif root == "random":
                self.uses_random = True
                if not self._first_random_line:
                    self._first_random_line = node.lineno
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").split(".")[0].lower()
        if mod in _FOREIGN_ENGINES:
            self._add(
                "forbidden_foreign_engine",
                node.lineno,
                f"Forbidden foreign engine import from '{node.module}'.",
                "Replace with engine.scene.scene.GameScene and engine.blocks.",
            )
        elif mod == "random":
            self.uses_random = True
            if not self._first_random_line:
                self._first_random_line = node.lineno
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev_draw = self._in_draw_method
        prev_stack = self._canvas_scale_stack
        self._canvas_scale_stack = []
        if node.name in _STATEFUL_DRAW_METHODS:
            self._in_draw_method = True
        self.generic_visit(node)
        self._in_draw_method = prev_draw
        self._canvas_scale_stack = prev_stack

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self._in_draw_method:
            attr = _is_self_attr(node.target)
            if attr and not attr.startswith("_"):
                self._add(
                    "stateful_draw",
                    node.lineno,
                    f"Stateful mutation 'self.{attr} ...=' inside draw()/update_frame() breaks deterministic scrubbing.",
                    f"Compute position/state deterministically from `frame` instead of mutating `self.{attr}`.",
                )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Constant) and node.value.value is False:
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr in ("enable_3d_body", "enable_25d"):
                    self._add(
                        "disabled_3d_character",
                        node.lineno,
                        f"Disabling `{tgt.attr}` forces legacy flat 2D character rendering.",
                        "Keep `enable_3d_body=True` and `enable_25d=True` for connected 3D + 2.5D studio characters.",
                    )
                elif (
                    isinstance(tgt, ast.Attribute)
                    and tgt.attr == "use_gl"
                    and isinstance(tgt.value, ast.Attribute)
                    and tgt.value.attr == "config"
                ):
                    self._add(
                        "disabled_3d_character",
                        node.lineno,
                        "Setting `config.use_gl = False` disables the 3D manifold character renderer.",
                        "Keep `use_gl=True` on all `PuppetCharacter` instances.",
                    )
        if self._in_draw_method:
            for tgt in node.targets:
                attr = _is_self_attr(tgt)
                if attr and not attr.startswith("_") and not isinstance(node.value, ast.Constant):
                    # Flag self.x = self.x + ... patterns inside draw()
                    for sub in ast.walk(node.value):
                        if _is_self_attr(sub) == attr:
                            self._add(
                                "stateful_draw",
                                node.lineno,
                                f"Stateful accumulation on 'self.{attr}' inside draw().",
                                f"Derive `self.{attr}` purely as a function of `frame`.",
                            )
                            break
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Mult):
            has_rect = _expr_calls_layout_rect(node.left) or _expr_calls_layout_rect(node.right)
            has_sc = _expr_uses_scale_mul(node)
            if has_rect and has_sc:
                self._add(
                    "layout_double_scale",
                    node.lineno,
                    "Double-scaling violation: `self.layout.rect(...)` already returns pixel-space coordinates; do not multiply by `sc`.",
                    "Pass `self.layout.rect(...)` directly without `* sc`.",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # 1. Font pre-scaling check: get_font(..., size * sc) or int(size * sc) passed to get_font / Formula
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id

        if func_name in ("get_font", "Formula", "MFormula"):
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if _expr_uses_scale_mul(arg):
                    self._add(
                        "font_prescale",
                        node.lineno,
                        f"Font pre-scaling violation in `{func_name}(...)`: never multiply font size by `sc`.",
                        f"Pass unscaled logical point size to `{func_name}(...)` directly.",
                    )
                    break

        # 2. self.s(self.layout.rect(...)) double scale
        if func_name == "s" and any(_expr_calls_layout_rect(a) for a in node.args):
            self._add(
                "layout_double_scale",
                node.lineno,
                "Double-scaling violation: passing `self.layout.rect(...)` into `self.s(...)`.",
                "Use `self.layout.rect(...)` outputs directly.",
            )

        # 2b. Presenter speech/expression, identity lock & 3D/2.5D enforcement
        if func_name in ("PuppetCharacter", "CharacterConfig", "replace", "resolve_character_config"):
            for kw in node.keywords:
                if kw.arg in ("use_gl", "enable_3d_body", "enable_25d") and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    self._add(
                        "disabled_3d_character",
                        node.lineno,
                        f"Passing `{kw.arg}=False` to `{func_name}(...)` reverts characters to legacy flat 2D limbs.",
                        f"Keep `{kw.arg}=True` so characters render with the connected 3D torso/arms + 2.5D pipeline.",
                    )
                elif not self.is_palette_file and func_name in ("replace", "resolve_character_config") and kw.arg in _CHARACTER_IDENTITY_LOCK_ATTRS:
                    self._add(
                        "character_identity_override",
                        node.lineno,
                        f"Overriding identity trait `{kw.arg}` inside a scene file breaks cross-video host consistency.",
                        "Lock face, hair, body, and signature glasses in `_brand/characters.py`, and use `wardrobe=` / `apply_video_wardrobe(...)` for per-video clothes.",
                        severity="warning",
                    )
        elif any(kw.arg in ("enable_3d_body", "enable_25d") and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in node.keywords):
            self._add(
                "disabled_3d_character",
                node.lineno,
                "Disabling `enable_3d_body` or `enable_25d` disables the 3D + 2.5D character pipeline.",
                "Keep `enable_3d_body=True` and `enable_25d=True` across all videos and Shorts.",
            )
        if func_name in ("speak_at", "talk_at"):
            self.uses_talking_rig = True
            if not self._first_talking_line:
                self._first_talking_line = node.lineno
        elif func_name in ("set_continuous_expression", "apply_mocap_at"):
            self.uses_dynamic_expression = True
        elif func_name in ("draw_studio_composited_character", "ShortsStageComposer"):
            self.uses_studio_compositor = True
        elif func_name == "set_symbol_color":
            # Detect partial single-index coloring of multi-letter leading \text{Word} in chained Formula(...).set_symbol_color(...)
            colored_idxs = set()
            base_expr = None
            cur = node
            while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr == "set_symbol_color":
                if cur.args:
                    arg0 = cur.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                        colored_idxs.add(arg0.value)
                    elif isinstance(arg0, (ast.List, ast.Tuple)):
                        for elt in arg0.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                                colored_idxs.add(elt.value)
                cur = cur.func.value
            if isinstance(cur, ast.Call):
                cname = cur.func.attr if isinstance(cur.func, ast.Attribute) else (cur.func.id if isinstance(cur.func, ast.Name) else "")
                if cname in ("Formula", "MFormula") and cur.args and isinstance(cur.args[0], ast.Constant) and isinstance(cur.args[0].value, str):
                    base_expr = cur.args[0].value.strip().strip("$").lstrip()
            if base_expr and base_expr.startswith(r"\text{") and 0 in colored_idxs:
                m_txt = re.match(r"\\text\{([A-Za-z]{2,})\}", base_expr)
                if m_txt:
                    word = m_txt.group(1)
                    if not all(k in colored_idxs for k in range(len(word))):
                        if not any(ln == node.lineno for ln, _, _ in self._formula_text_color_issues):
                            self._formula_text_color_issues.append((node.lineno, word, len(word)))
        elif func_name == "save" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and "canvas" in node.func.value.id.lower():
            self._canvas_scale_stack.append(self._canvas_scale_stack[-1] if self._canvas_scale_stack else False)
        elif func_name == "scale" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and "canvas" in node.func.value.id.lower():
            if self._canvas_scale_stack:
                self._canvas_scale_stack[-1] = True
        elif func_name == "restore" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and "canvas" in node.func.value.id.lower():
            if self._canvas_scale_stack:
                self._canvas_scale_stack.pop()
        elif func_name == "enable_micro_motion":
            has_drift_false = any(
                kw.arg == "camera_drift" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                for kw in node.keywords
            )
            if not has_drift_false and not self._micro_motion_drift_line:
                self._micro_motion_drift_line = node.lineno
        elif func_name in ("draw_studio_panel", "draw_glass_panel", "draw_card"):
            self.uses_fixed_ui_panels = True
            if func_name == "draw_studio_panel" and any(self._canvas_scale_stack):
                variant_val = "glass_card"
                for kw in node.keywords:
                    if kw.arg == "variant" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        variant_val = kw.value.value
                        break
                if variant_val in ("glass_card", "window_panel"):
                    self._add(
                        "panel_inside_canvas_zoom",
                        node.lineno,
                        f"`draw_studio_panel(variant='{variant_val}')` called inside an active `canvas.scale(...)` block.",
                        "Call `canvas.restore()` before drawing fixed HUD/UI cards so card headers never drift or stretch with stage zoom.",
                        severity="warning",
                    )

        # 3. Random determinism tracking
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mod_name = node.func.value.id
            if mod_name == "random":
                if node.func.attr in ("seed", "Random"):
                    self.seeds_random = True
                else:
                    self.uses_random = True
                    if not self._first_random_line:
                        self._first_random_line = node.lineno

        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if not self.is_palette_file and isinstance(node.value, str):
            val = node.value.strip()
            if _HEX_COLOR_RE.match(val):
                self._add(
                    "hardcoded_hex_color",
                    node.lineno,
                    f"Hardcoded hex color '{val}' found outside palette.py.",
                    "Read brand colors from `spec.palette` / `clients/<name>/_brand/palette.py`.",
                )
        self.generic_visit(node)


def lint_scene_ast(file_path: Union[str, os.PathLike]) -> List[QAFinding]:
    """
    Runs Stage 1 static AST contract verification on a single Python scene/block file.
    Returns a list of ``QAFinding`` violations (empty means clean).
    """
    p = Path(file_path)
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))

    is_palette = p.name == "palette.py" or "_brand" in p.parts
    visitor = _SceneASTVisitor(str(p), src.splitlines(), is_palette_file=is_palette)
    visitor.visit(tree)

    if visitor.uses_random and not visitor.seeds_random:
        visitor._add(
            "nondeterministic_random",
            visitor._first_random_line or 1,
            "Unseeded `random` usage makes frame renders non-deterministic across workers.",
            "Use `random.Random(seed)` or call `random.seed(...)` before sampling.",
        )

    if visitor.uses_talking_rig and not visitor.uses_dynamic_expression:
        visitor._add(
            "missing_dynamic_expression",
            visitor._first_talking_line or 1,
            "Talking presenter uses speak_at()/talk_at() without dynamic set_continuous_expression() morphing.",
            "Drive phrase-synced facial & additive mouth emotion curves via `char.set_continuous_expression(weights, smile_bias=..., lock_thinking_arm=True)`.",
            severity="warning",
        )

    if visitor.uses_talking_rig and not visitor.uses_studio_compositor and not is_palette:
        visitor._add(
            "uncomposited_talking_character",
            visitor._first_talking_line or 1,
            "Talking presenter does not use `draw_studio_composited_character(...)` (or `ShortsStageComposer`), so scene lighting/grading is bypassed.",
            "Render talking characters through `draw_studio_composited_character(...)` with scene-matched `key_rim_color`, `fill_rim_color`, and `ambient_rgb`.",
            severity="warning",
        )

    if visitor.uses_fixed_ui_panels and visitor._micro_motion_drift_line:
        visitor._add(
            "micro_motion_camera_drift_with_panels",
            visitor._micro_motion_drift_line,
            "Scene calls `enable_micro_motion()` without `camera_drift=False` while rendering fixed UI cards.",
            "Pass `camera_drift=False` to `enable_micro_motion(...)` so handheld camera drift never makes card text float.",
            severity="warning",
        )

    for ln, word, wlen in visitor._formula_text_color_issues:
        visitor._add(
            "partial_text_symbol_color",
            ln,
            f"Only part of leading `\\text{{{word}}}` ({wlen} glyphs) was colored via `.set_symbol_color(0, ...)`.",
            f"Use `\\textcolor{{#HEX}}{{\\text{{{word}}}}}` or `.set_symbol_range(0, {wlen}, color)` so the whole word is colored cleanly.",
            severity="warning",
        )

    return visitor.findings


def lint_directory_ast(directory: Union[str, os.PathLike]) -> List[QAFinding]:
    """Recursively AST-lints all `.py` files under ``directory``."""
    root = Path(directory)
    findings: List[QAFinding] = []
    if not root.exists():
        return findings
    for py_file in sorted(root.rglob("*.py")):
        if py_file.name.startswith("_") and py_file.name != "__init__.py":
            # Still lint CLI/internal files except __pycache__
            pass
        findings.extend(lint_scene_ast(py_file))
    return findings


# ── Stage 2: WCAG Contrast, Motion Delta & Cut-Boundary Black-Frame Probe ────

def _srgb_channel_to_linear(c: int) -> float:
    x = max(0.0, min(1.0, float(c) / 255.0))
    return (x / 12.92) if x <= 0.03928 else (((x + 0.055) / 1.055) ** 2.4)


def wcag_relative_luminance(rgb: Tuple[int, int, int]) -> float:
    """Computes WCAG 2.1 relative luminance in [0.0, 1.0] for an (R, G, B) tuple."""
    r = _srgb_channel_to_linear(rgb[0])
    g = _srgb_channel_to_linear(rgb[1])
    b = _srgb_channel_to_linear(rgb[2])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def compute_wcag_contrast(fg_rgb: Tuple[int, int, int], bg_rgb: Tuple[int, int, int]) -> float:
    """Computes WCAG 2.1 contrast ratio in [1.0, 21.0]. AA requires >= 4.5 for body/captions."""
    l1 = wcag_relative_luminance(fg_rgb)
    l2 = wcag_relative_luminance(bg_rgb)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def lift_color_to_contrast(
    fg_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int],
    min_ratio: float = 5.0,
) -> Tuple[int, int, int]:
    """
    Adjusts ``fg_rgb`` toward bright tinted white (on dark backgrounds) or deep ink
    (on light backgrounds) until WCAG contrast ratio >= ``min_ratio``.
    """
    if compute_wcag_contrast(fg_rgb, bg_rgb) >= min_ratio:
        return (int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2]))

    bg_lum = wcag_relative_luminance(bg_rgb)
    target = (242, 248, 255) if bg_lum < 0.5 else (12, 16, 28)

    for step in range(1, 101):
        t = step / 100.0
        cand = (
            int(round(fg_rgb[0] + (target[0] - fg_rgb[0]) * t)),
            int(round(fg_rgb[1] + (target[1] - fg_rgb[1]) * t)),
            int(round(fg_rgb[2] + (target[2] - fg_rgb[2]) * t)),
        )
        if compute_wcag_contrast(cand, bg_rgb) >= min_ratio:
            return cand
    return target


def probe_spec_contrast(spec: Dict[str, Any], min_aa_ratio: float = 4.5) -> List[QAFinding]:
    """
    Verifies palette contrast tokens used by text/captions in ``spec`` meet WCAG AA (>= 4.5:1).
    Emits structured auto-repairable ``QAFinding`` entries if violated.
    """
    palette = load_client_palette(spec.get("client"), overrides=spec.get("palette_overrides"))
    bg = palette.get("BG", (5, 8, 18))
    card = palette.get("CARD", (12, 18, 34))

    checks = [
        ("TEXT_MAIN", "BG", min_aa_ratio),
        ("TEXT_BODY", "BG", min_aa_ratio),
        ("TEXT_BODY", "CARD", min_aa_ratio),
        ("MUTED", "BG", min_aa_ratio),
    ]
    findings: List[QAFinding] = []
    seen_tokens = set()

    for fg_key, bg_key, req_ratio in checks:
        fg_rgb = palette.get(fg_key, (240, 246, 255))
        bg_rgb = palette.get(bg_key, bg)
        ratio = compute_wcag_contrast(fg_rgb, bg_rgb)
        if ratio < req_ratio:
            # Always contrast-lift against both BG and CARD so fixed color satisfies both
            fixed = lift_color_to_contrast(fg_rgb, bg_rgb, min_ratio=max(req_ratio + 0.5, 5.2))
            fixed = lift_color_to_contrast(fixed, bg, min_ratio=max(req_ratio + 0.5, 5.2))
            fixed = lift_color_to_contrast(fixed, card, min_ratio=max(req_ratio + 0.5, 5.2))
            if fg_key not in seen_tokens:
                seen_tokens.add(fg_key)
                findings.append(
                    QAFinding(
                        stage="probe",
                        code="contrast_low",
                        severity="error",
                        message=(
                            f"Caption/text token '{fg_key}' {fg_rgb} on '{bg_key}' {bg_rgb} "
                            f"has WCAG contrast {ratio:.2f}:1 (< {req_ratio:.1f}:1 AA requirement)."
                        ),
                        file_or_target=f"palette.{fg_key}",
                        repair_hint=f"Override `palette_overrides.{fg_key}` to {list(fixed)}.",
                        patch={"palette_overrides": {fg_key: list(fixed)}},
                    )
                )
    return findings


def probe_video_motion_and_cuts(
    video_path: Union[str, os.PathLike],
    cut_frames: Optional[Sequence[int]] = None,
    intentional_dip_frames: Optional[Sequence[int]] = None,
    static_window_sec: float = 1.5,
    min_changed_pixel_ratio: float = 0.005,
    pixel_diff_threshold: int = 6,
    black_luma_threshold: int = 12,
    black_frame_ratio: float = 0.95,
    cut_window_radius: int = 5,
) -> Tuple[List[QAFinding], Dict[str, Any]]:
    """
    Analyzes rendered video frames (fast at 480p) for:
      1. Static slideshow windows: >= 1.5s contiguous windows with < 0.5% pixels changing.
      2. Unexpected black frames (> 95% black) within ±5 frames of cut boundaries.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video for Stage 2 probe: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    win_len = max(2, int(round(static_window_sec * fps)))

    dip_set = set(int(f) for f in (intentional_dip_frames or []))
    cut_check_frames = set()
    for cf in (cut_frames or []):
        for off in range(-cut_window_radius, cut_window_radius + 1):
            f_idx = int(cf) + off
            if f_idx >= 0 and not any(abs(f_idx - d) <= cut_window_radius + 2 for d in dip_set):
                cut_check_frames.add(f_idx)

    findings: List[QAFinding] = []
    changed_ratios: List[float] = []
    black_frames_found: List[int] = []
    prev_small: Optional[np.ndarray] = None
    idx = 0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            # Downscale large streams to ~480p height for fast deterministic probing
            h, w = bgr.shape[:2]
            if h > 480:
                new_w = max(1, int(round(w * (480.0 / h))))
                small = cv2.resize(bgr, (new_w, 480), interpolation=cv2.INTER_AREA)
            else:
                small = bgr

            # Cut boundary black-frame check (also check opening frame 0)
            # Flag dead/empty black frames: either completely solid black (>=99.8% dark),
            # or >95% dark with near-zero foreground signal (std < 3.5 and max < 40).
            if idx in cut_check_frames or (idx == 0 and 0 not in dip_set):
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                blk_ratio = float(np.mean(gray < black_luma_threshold))
                std_luma = float(np.std(gray))
                max_luma = int(np.max(gray))
                if blk_ratio >= 0.998 or (blk_ratio >= black_frame_ratio and (std_luma < 3.5 or max_luma < 32)):
                    black_frames_found.append(idx)

            if prev_small is not None:
                diff = np.max(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)), axis=2)
                ratio = float(np.mean(diff >= pixel_diff_threshold))
                changed_ratios.append(ratio)

            prev_small = small
            idx += 1
    finally:
        cap.release()

    # Check sliding windows of `win_len` frames for static slideshow spans
    static_spans: List[Tuple[int, int, float]] = []
    if len(changed_ratios) >= win_len:
        i = 0
        while i <= len(changed_ratios) - win_len:
            win = changed_ratios[i : i + win_len]
            max_chg = max(win)
            mean_chg = sum(win) / len(win)
            if max_chg < min_changed_pixel_ratio and mean_chg < min_changed_pixel_ratio:
                end_i = i + win_len
                while end_i < len(changed_ratios) and changed_ratios[end_i] < min_changed_pixel_ratio:
                    end_i += 1
                static_spans.append((i, end_i, mean_chg))
                i = end_i
            else:
                i += 1

    for s_f, e_f, mean_chg in static_spans:
        s_sec = s_f / max(1.0, fps)
        e_sec = e_f / max(1.0, fps)
        findings.append(
            QAFinding(
                stage="probe",
                code="static_slideshow_window",
                severity="error",
                message=(
                    f"Static slideshow detected between {s_sec:.2f}s–{e_sec:.2f}s "
                    f"(frames {s_f}–{e_f}, mean pixel delta {mean_chg * 100:.3f}% < {min_changed_pixel_ratio * 100:.2f}%)."
                ),
                file_or_target=str(video_path),
                repair_hint="Break static span into animated cascade steps, add kinetic motion, or shorten beat duration.",
            )
        )

    if black_frames_found:
        findings.append(
            QAFinding(
                stage="probe",
                code="unexpected_black_frame",
                severity="error",
                message=(
                    f"Detected {len(black_frames_found)} >95% black frame(s) near cut boundaries: "
                    f"{black_frames_found[:8]}"
                ),
                file_or_target=str(video_path),
                repair_hint="Remove slow fade-from-black intros or verify scene clear/draw at cut boundary.",
            )
        )

    metrics = {
        "fps": fps,
        "frames_probed": idx,
        "expected_frames": total_frames,
        "mean_pixel_delta_pct": round((sum(changed_ratios) / max(1, len(changed_ratios))) * 100.0, 4),
        "static_windows": len(static_spans),
        "black_cut_frames": black_frames_found,
    }
    return findings, metrics


# ── Stage 3: Contact Sheet Builder & Vision Rubric ───────────────────────────

def build_contact_sheet(
    video_path: Union[str, os.PathLike],
    output_png: Union[str, os.PathLike],
    beat_infos: Optional[Sequence[Any]] = None,
    cols: int = 4,
    tile_w: Optional[int] = None,
    tile_h: Optional[int] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Extracts key beat frames (hook frame 0, beat midpoints, and 3-frame transition
    strips around beat cuts) into an annotated PNG contact sheet via Google Skia.
    Automatically preserves source aspect ratio (e.g. 216x384 for 9:16 Shorts,
    384x216 for 16:9 videos) when ``tile_w`` / ``tile_h`` are omitted.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video for contact sheet: {video_path}")

    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    sample_specs: List[Tuple[int, str]] = [(0, "HOOK f=0 (0.00s)")]
    if beat_infos:
        for idx, b in enumerate(beat_infos):
            s = int(getattr(b, "start_frame", 0))
            d = int(getattr(b, "duration_frames", 30))
            bid = str(getattr(b, "beat_id", f"beat_{idx+1}"))
            mid = min(total_frames - 1, s + max(1, d // 2))
            sample_specs.append((mid, f"{bid} mid f={mid}"))
            if idx < len(beat_infos) - 1:
                cut_f = min(total_frames - 1, s + d)
                for off in (-2, 0, 2):
                    tf = max(0, min(total_frames - 1, cut_f + off))
                    sample_specs.append((tf, f"CUT {bid}->next ({off:+d}f)"))
    else:
        for frac in (0.15, 0.35, 0.55, 0.75, 0.90):
            f_idx = min(total_frames - 1, int(total_frames * frac))
            sample_specs.append((f_idx, f"t={f_idx / fps:.2f}s (f={f_idx})"))

    # Deduplicate frame indices while preserving order
    seen_f = set()
    unique_samples: List[Tuple[int, str]] = []
    for f_idx, lbl in sample_specs:
        if f_idx not in seen_f:
            seen_f.add(f_idx)
            unique_samples.append((f_idx, lbl))
    unique_samples = unique_samples[:16]

    frames_rgb: List[Tuple[np.ndarray, str]] = []
    for f_idx, lbl in unique_samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if ok:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_rgb.append((rgb, lbl))
    cap.release()

    if not frames_rgb:
        raise RuntimeError(f"Failed to extract any frames from {video_path}")

    # Analyze frame 0 (hook arrest density) & 60-30-10 dark-canvas vs chroma balance
    f0 = frames_rgb[0][0]
    src_h, src_w = f0.shape[:2]
    if tile_w is None and tile_h is None:
        max_edge = 384
        if src_w >= src_h:
            eff_tile_w = max_edge
            eff_tile_h = max(96, int(round(max_edge * (float(src_h) / max(1, src_w)))))
        else:
            eff_tile_h = max_edge
            eff_tile_w = max(96, int(round(max_edge * (float(src_w) / max(1, src_h)))))
    elif tile_w is not None and tile_h is None:
        eff_tile_w = int(tile_w)
        eff_tile_h = max(96, int(round(eff_tile_w * (float(src_h) / max(1, src_w)))))
    elif tile_h is not None and tile_w is None:
        eff_tile_h = int(tile_h)
        eff_tile_w = max(96, int(round(eff_tile_h * (float(src_w) / max(1, src_h)))))
    else:
        eff_tile_w, eff_tile_h = int(tile_w), int(tile_h)

    f0_gray = cv2.cvtColor(f0, cv2.COLOR_RGB2GRAY)
    hook_nonblack_ratio = float(np.mean(f0_gray > 14))
    hook_std = float(np.std(f0_gray))

    pad = 16
    hdr_h = 46
    lbl_h = 26
    n_tiles = len(frames_rgb)
    cols = max(1, min(cols, n_tiles))
    rows = int(math.ceil(n_tiles / float(cols)))

    sheet_w = pad + cols * (eff_tile_w + pad)
    sheet_h = hdr_h + pad + rows * (eff_tile_h + lbl_h + pad)

    surf = skia.Surface(sheet_w, sheet_h)
    canvas = surf.getCanvas()
    canvas.clear(skia.Color(8, 12, 24, 255))

    hdr_font = skia.Font(None, 22)
    lbl_font = skia.Font(None, 14)
    hdr_paint = skia.Paint(Color=skia.Color(240, 246, 255, 255), AntiAlias=True)
    lbl_paint = skia.Paint(Color=skia.Color(0, 229, 255, 255), AntiAlias=True)
    border_paint = skia.Paint(Color=skia.Color(40, 58, 92, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5)

    canvas.drawString(
        f"QA CONTACT SHEET | {Path(video_path).name} | {n_tiles} samples | Mobile-sim 375px check",
        float(pad),
        30.0,
        hdr_font,
        hdr_paint,
    )

    for idx, (rgb, lbl) in enumerate(frames_rgb):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (eff_tile_w + pad)
        y0 = hdr_h + pad + r * (eff_tile_h + lbl_h + pad)

        resized = cv2.resize(rgb, (eff_tile_w, eff_tile_h), interpolation=cv2.INTER_AREA)
        rgba = np.dstack([resized, np.full((eff_tile_h, eff_tile_w), 255, dtype=np.uint8)])
        sk_img = skia.Image.fromarray(rgba, colorType=skia.ColorType.kRGBA_8888_ColorType)
        canvas.drawImage(sk_img, float(x0), float(y0))
        canvas.drawRect(skia.Rect.MakeXYWH(x0, y0, eff_tile_w, eff_tile_h), border_paint)
        canvas.drawString(lbl, float(x0 + 4), float(y0 + eff_tile_h + 18), lbl_font, lbl_paint)

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    snap = surf.makeImageSnapshot()
    snap.save(str(out_p), skia.EncodedImageFormat.kPNG, 100)

    vision_metrics = {
        "tiles_rendered": n_tiles,
        "hook_nonblack_ratio": round(hook_nonblack_ratio, 4),
        "hook_luma_std": round(hook_std, 2),
    }
    return out_p, vision_metrics


def format_vision_rubric_prompt(video_name: str, contact_sheet_path: Path) -> str:
    """Builds the structured 5-point multimodal LLM review rubric."""
    lines = [
        f"Review QA contact sheet `{contact_sheet_path.name}` for `{video_name}` against all 5 broadcast checks:",
    ]
    for i, item in enumerate(_VISION_RUBRIC_ITEMS, start=1):
        lines.append(f"{i}. {item}")
    lines.append("Respond with JSON: {\"passed\": bool, \"issues\": [{\"check\": int, \"reason\": str, \"beat_id\": str}]}.")
    return "\n".join(lines)


# ── Stage 4: Audio & Stream Sync Verification ────────────────────────────────

def _ffprobe_streams(media_path: Union[str, os.PathLike]) -> List[Dict[str, Any]]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,codec_name,duration,sample_rate,channels",
        "-of", "json", str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout).get("streams", [])


def verify_audio_stream(
    video_path: Union[str, os.PathLike],
    require_audio: bool = True,
    target_lufs: float = BROADCAST_TARGET_LUFS,
    lufs_tolerance: float = 0.5,
    max_tp_db: float = BROADCAST_TARGET_TP,
    max_sync_delta_s: float = 0.040,
) -> Tuple[List[QAFinding], Dict[str, Any]]:
    """
    Stage 4 verification using `ffprobe` + `loudnorm`:
      - Audio stream present (if `require_audio=True`)
      - Integrated loudness within `target_lufs ± lufs_tolerance` (-14.0 ± 0.5 LUFS)
      - True peak <= `max_tp_db` (-1.5 dBTP)
      - Track is non-silent (integrated_lufs > -45 LUFS)
      - |video_duration - audio_duration| <= 40 ms
    """
    streams = _ffprobe_streams(video_path)
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    findings: List[QAFinding] = []
    metrics: Dict[str, Any] = {
        "has_video": bool(v_streams),
        "has_audio": bool(a_streams),
    }

    if not v_streams:
        findings.append(
            QAFinding("audio", "missing_video_stream", "error", f"No video stream found in {video_path}", str(video_path))
        )
        return findings, metrics

    v_dur = float(v_streams[0].get("duration") or 0.0)
    metrics["video_duration_s"] = round(v_dur, 4)

    if not a_streams:
        if require_audio:
            findings.append(
                QAFinding(
                    stage="audio",
                    code="missing_audio_stream",
                    severity="error",
                    message=f"Expected audio stream missing in {video_path}.",
                    file_or_target=str(video_path),
                    repair_hint="Run SoundDirector.mix() to master narration/SFX and mux audio_master.aac.",
                )
            )
        return findings, metrics

    a_dur = float(a_streams[0].get("duration") or 0.0)
    sync_delta_s = abs(v_dur - a_dur)
    metrics["audio_duration_s"] = round(a_dur, 4)
    metrics["av_sync_delta_s"] = round(sync_delta_s, 4)

    if v_dur > 0 and a_dur > 0 and sync_delta_s > max_sync_delta_s:
        findings.append(
            QAFinding(
                stage="audio",
                code="av_duration_mismatch",
                severity="error",
                message=f"Video ({v_dur:.3f}s) and audio ({a_dur:.3f}s) differ by {sync_delta_s * 1000:.1f} ms (> 40 ms).",
                file_or_target=str(video_path),
                repair_hint="Re-trim or pad audio master to match video duration before muxing.",
            )
        )

    measured = measure_audio_loudness(video_path, target_lufs=target_lufs, target_tp=max_tp_db)
    i_lufs = float(measured.get("input_i", -99.0))
    tp_db = float(measured.get("input_tp", -99.0))
    metrics["integrated_lufs"] = round(i_lufs, 2)
    metrics["true_peak_dbtp"] = round(tp_db, 2)

    if not math.isfinite(i_lufs) or i_lufs <= -45.0:
        findings.append(
            QAFinding(
                stage="audio",
                code="audio_silent",
                severity="error",
                message=f"Audio stream appears silent ({i_lufs:.2f} LUFS).",
                file_or_target=str(video_path),
                repair_hint="Verify narration WAV and SoundDirector mix levels before mastering.",
            )
        )
    elif abs(i_lufs - target_lufs) > lufs_tolerance:
        findings.append(
            QAFinding(
                stage="audio",
                code="audio_loudness_out_of_spec",
                severity="error",
                message=f"Integrated loudness {i_lufs:.2f} LUFS outside {target_lufs:.1f} ± {lufs_tolerance:.1f} LUFS.",
                file_or_target=str(video_path),
                repair_hint="Run two-pass FFmpeg loudnorm mastering via SoundDirector.",
            )
        )

    if math.isfinite(tp_db) and tp_db > (max_tp_db + 0.1):
        findings.append(
            QAFinding(
                stage="audio",
                code="audio_true_peak_clip",
                severity="error",
                message=f"True peak {tp_db:.2f} dBTP exceeds broadcast limit ({max_tp_db:.1f} dBTP).",
                file_or_target=str(video_path),
                repair_hint="Apply TP limiting via SoundDirector two-pass loudnorm.",
            )
        )

    return findings, metrics


# ── Auto-Repair Engine ───────────────────────────────────────────────────────

def auto_repair_spec(spec: Dict[str, Any], report: QAReport) -> Tuple[Dict[str, Any], List[str]]:
    """
    Applies structured deterministic repair patches derived from ``QAFinding`` entries
    onto a deep copy of ``spec``. Returns ``(repaired_spec, applied_descriptions)``.
    """
    patched = copy.deepcopy(spec)
    applied: List[str] = []

    for finding in report.errors:
        if finding.patch and "palette_overrides" in finding.patch:
            cur = dict(patched.get("palette_overrides") or {})
            for tok, rgb in finding.patch["palette_overrides"].items():
                cur[tok] = rgb
                applied.append(f"Lifted palette_overrides.{tok} -> {rgb} for WCAG AA contrast")
            patched["palette_overrides"] = cur
        elif finding.code == "unexpected_black_frame":
            # Ensure opening beat isn't starting with dark black fade
            beats = patched.get("beats") or []
            if beats and beats[0].get("block") == "FadeBlackTransition":
                beats[0]["block"] = "KineticHookTakeover"
                applied.append("Replaced leading black transition with KineticHookTakeover")
        elif finding.code == "static_slideshow_window":
            # Clamp overly long static beats or insert subtle crossfade transitions
            beats = patched.get("beats") or []
            for idx, b in enumerate(beats):
                dur = float(b.get("duration_s", 3.0))
                if dur > 2.5 and b.get("duration_s") is not None:
                    b["duration_s"] = 2.0
                    applied.append(f"Tightened beat '{b.get('id', idx)}' duration_s {dur} -> 2.0s to eliminate static window")
                if idx < len(beats) - 1 and not b.get("transition"):
                    b["transition"] = "crossfade"
                    applied.append(f"Added crossfade transition after beat '{b.get('id', idx)}'")

    return patched, applied


# ── Orchestrator ─────────────────────────────────────────────────────────────

class QAGate:
    """
    Executes the 4-stage QA verification pipeline and optional 3-loop auto-repair
    workflow for generated scene files, declarative specs, and rendered MP4s.
    """

    def __init__(
        self,
        max_repair_loops: int = 3,
        vision_reviewer: Optional[Callable[[Path, str], Dict[str, Any]]] = None,
    ) -> None:
        self.max_repair_loops = max(1, int(max_repair_loops))
        self.vision_reviewer = vision_reviewer

    def run(
        self,
        video_path: Optional[Union[str, os.PathLike]] = None,
        spec: Optional[Union[Dict[str, Any], str, os.PathLike]] = None,
        scene_paths: Optional[Sequence[Union[str, os.PathLike]]] = None,
        beat_infos: Optional[Sequence[Any]] = None,
        work_dir: Union[str, os.PathLike] = "scratch/qa_gate",
        require_audio: bool = False,
        attempt: int = 1,
    ) -> QAReport:
        """Runs Stage 1 (AST), Stage 2 (480p Probe), Stage 3 (Contact Sheet), Stage 4 (Audio)."""
        findings: List[QAFinding] = []
        stage_status: Dict[str, str] = {}
        metrics: Dict[str, Any] = {}
        spec_dict = parse_spec_data(str(spec) if isinstance(spec, Path) else spec) if spec is not None else None

        # ── Stage 1: AST Linter ────────────────────────────────────────────────
        ast_targets: List[Path] = []
        if scene_paths:
            for sp in scene_paths:
                p = Path(sp)
                if p.is_dir():
                    findings.extend(lint_directory_ast(p))
                elif p.is_file():
                    ast_targets.append(p)
        elif spec_dict is not None:
            # Lint all block files referenced by beats in spec_dict
            from engine.blocks import get_block
            import inspect
            seen_mod = set()
            for beat in spec_dict.get("beats", []):
                try:
                    cls = get_block(str(beat["block"]))
                    src_f = inspect.getsourcefile(cls)
                    if src_f and src_f not in seen_mod:
                        seen_mod.add(src_f)
                        ast_targets.append(Path(src_f))
                except Exception:
                    continue

        for p in ast_targets:
            findings.extend(lint_scene_ast(p))

        ast_errs = [f for f in findings if f.stage == "ast" and f.severity == "error"]
        stage_status["ast"] = "fail" if ast_errs else ("pass" if (ast_targets or scene_paths) else "skipped")

        # ── Stage 2: Motion, Contrast & Cut-Boundary Probe ─────────────────────
        probe_findings: List[QAFinding] = []
        if spec_dict is not None:
            probe_findings.extend(probe_spec_contrast(spec_dict))

        if video_path and os.path.exists(video_path):
            cut_frames: List[int] = []
            dip_frames: List[int] = []
            if beat_infos:
                for b in beat_infos[:-1]:
                    cut_f = int(b.start_frame) + int(b.duration_frames)
                    cut_frames.append(cut_f)
                    trans = str(getattr(b, "transition_out", "") or "").lower()
                    if "dip" in trans or "black" in trans:
                        dip_frames.append(cut_f)
            m_findings, m_metrics = probe_video_motion_and_cuts(
                video_path,
                cut_frames=cut_frames,
                intentional_dip_frames=dip_frames,
            )
            probe_findings.extend(m_findings)
            metrics["probe"] = m_metrics

        findings.extend(probe_findings)
        probe_errs = [f for f in probe_findings if f.severity == "error"]
        stage_status["probe"] = "fail" if probe_errs else ("pass" if (video_path or spec_dict is not None) else "skipped")

        # ── Stage 3: Contact Sheet & Vision Review ─────────────────────────────
        contact_sheet_path: Optional[str] = None
        rubric_prompt: Optional[str] = None
        vision_findings: List[QAFinding] = []

        if video_path and os.path.exists(video_path):
            sheet_file = Path(work_dir) / f"qa_contact_sheet_attempt_{attempt}.png"
            sheet_p, v_metrics = build_contact_sheet(video_path, sheet_file, beat_infos=beat_infos)
            contact_sheet_path = str(sheet_p)
            rubric_prompt = format_vision_rubric_prompt(Path(video_path).name, sheet_p)
            metrics["vision"] = v_metrics

            if v_metrics["hook_nonblack_ratio"] < 0.005 or v_metrics["hook_luma_std"] < 4.0:
                vision_findings.append(
                    QAFinding(
                        stage="vision",
                        code="weak_opening_hook_frame",
                        severity="warning",
                        message="Frame 0 hook appears nearly uniform/dark; ensure first frame has visible typography or shape.",
                        file_or_target=str(sheet_p),
                        repair_hint="Ensure beat 1 shows visible element by frame 0 (avoid 100% alpha=0 start).",
                    )
                )

            if self.vision_reviewer is not None:
                vlm_res = self.vision_reviewer(sheet_p, rubric_prompt) or {}
                if not vlm_res.get("passed", True):
                    for iss in vlm_res.get("issues", []):
                        vision_findings.append(
                            QAFinding(
                                stage="vision",
                                code="vision_rubric_failure",
                                severity="error",
                                message=str(iss.get("reason", "Failed vision rubric check")),
                                file_or_target=str(sheet_p),
                                beat_id=iss.get("beat_id"),
                            )
                        )

        findings.extend(vision_findings)
        vis_errs = [f for f in vision_findings if f.severity == "error"]
        stage_status["vision"] = "fail" if vis_errs else ("pass" if contact_sheet_path else "skipped")

        # ── Stage 4: Audio Verification ────────────────────────────────────────
        audio_findings: List[QAFinding] = []
        if video_path and os.path.exists(video_path):
            a_findings, a_metrics = verify_audio_stream(video_path, require_audio=require_audio)
            audio_findings.extend(a_findings)
            metrics["audio"] = a_metrics
            a_errs = [f for f in a_findings if f.severity == "error"]
            stage_status["audio"] = "fail" if a_errs else ("pass" if a_metrics.get("has_audio") or require_audio else "skipped")
        else:
            stage_status["audio"] = "skipped"

        findings.extend(audio_findings)
        passed = not any(f.severity == "error" for f in findings)

        return QAReport(
            passed=passed,
            stage_status=stage_status,
            findings=findings,
            metrics=metrics,
            contact_sheet_path=contact_sheet_path,
            vision_rubric_prompt=rubric_prompt,
            attempt=attempt,
        )

    def run_with_autorepair(
        self,
        spec: Union[Dict[str, Any], str, os.PathLike],
        output_path: Union[str, os.PathLike],
        work_dir: Union[str, os.PathLike] = "scratch/qa_gate",
        probe_480p: bool = True,
        require_audio: bool = False,
    ) -> Tuple[Dict[str, Any], QAReport, List[str]]:
        """
        Compiles a video spec (at fast 480p if ``probe_480p=True``), executes all 4 QA
        stages, and auto-repairs recoverable failures up to ``self.max_repair_loops`` (3).
        """
        current_spec = parse_spec_data(str(spec) if isinstance(spec, Path) else spec)
        repair_history: List[str] = []
        final_report: Optional[QAReport] = None

        for attempt in range(1, self.max_repair_loops + 1):
            probe_spec = copy.deepcopy(current_spec)
            if probe_480p:
                probe_spec["format"] = "16x9_480p"
                probe_spec["preset"] = "ultrafast"

            _, beat_infos = assemble_video_project(probe_spec, output_path=str(output_path))
            rendered_mp4 = compile_video_spec(probe_spec, output_path=str(output_path))

            report = self.run(
                video_path=rendered_mp4,
                spec=current_spec,
                beat_infos=beat_infos,
                work_dir=work_dir,
                require_audio=require_audio,
                attempt=attempt,
            )
            final_report = report

            if report.passed:
                # Re-render at full spec resolution if we probed at 480p and spec wasn't already 480p
                if probe_480p and str(current_spec.get("format", "")).lower() not in ("16x9_480p", "480p", "sd"):
                    compile_video_spec(current_spec, output_path=str(output_path))
                return current_spec, report, repair_history

            if attempt < self.max_repair_loops:
                repaired_spec, applied = auto_repair_spec(current_spec, report)
                if not applied:
                    break
                repair_history.extend(f"[Attempt {attempt}] {desc}" for desc in applied)
                current_spec = repaired_spec

        assert final_report is not None
        return current_spec, final_report, repair_history


# ── CLI Entry Point ──────────────────────────────────────────────────────────

def _main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Automated 4-Stage Video QA Gate")
    parser.add_argument("--spec", type=str, default=None, help="Path to video_spec.yaml/.json")
    parser.add_argument("--video", type=str, default=None, help="Path to rendered MP4 file")
    parser.add_argument("--lint-dir", type=str, default=None, help="Directory or scene .py file for AST lint")
    parser.add_argument("--require-audio", action="store_true", help="Fail if audio stream missing or out of -14 LUFS spec")
    parser.add_argument("--autorepair-out", type=str, default=None, help="Run full compile + 3-loop auto-repair to output MP4")
    parser.add_argument("--report-out", type=str, default=None, help="Optional JSON path to save QAReport")
    args = parser.parse_args()

    gate = QAGate()
    if args.autorepair_out and args.spec:
        _, report, repairs = gate.run_with_autorepair(
            spec=args.spec,
            output_path=args.autorepair_out,
            require_audio=args.require_audio,
        )
        if repairs:
            print("Applied repairs:")
            for r in repairs:
                print(f"  * {r}")
    else:
        report = gate.run(
            video_path=args.video,
            spec=args.spec,
            scene_paths=[args.lint_dir] if args.lint_dir else None,
            require_audio=args.require_audio,
        )

    print(report.format_summary())
    if args.report_out:
        report.save(args.report_out)
    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    _main()
