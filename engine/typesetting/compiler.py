"""
Google Skia Typesetting Engine — Native In-Memory Typst Compilation Pipeline.
Compiles mathematical equations, formulas, and rich documents to subpixel SVG vector geometry
via native in-process Typst Rust bindings (zero OS subprocess overhead, zero disk clutter).
"""

import hashlib
import html
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import typst

from engine.core.font import resolve_font_family_name
from ._latex_rules import MATH_FUNCTIONS, NAMED_COLORS, convert_latex_math

__all__ = [
    "FONTS_DIR",
    "MATH_FUNCTIONS",
    "NAMED_COLORS",
    "clear_svg_cache",
    "compile_pdf",
    "compile_typst",
    "latex_to_typst",
]

FONTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
_MAX_SVG_CACHE = 512
_SVG_MEMORY_CACHE: Dict[str, str] = {}


def clear_svg_cache() -> int:
    """Clears all cached Typst SVG entries from memory and returns the evicted count."""
    mem_count = len(_SVG_MEMORY_CACHE)
    _SVG_MEMORY_CACHE.clear()
    return mem_count


def _store_svg_cache(key: str, svg_str: str) -> None:
    """Inserts a compiled SVG string into the bounded cache."""
    if len(_SVG_MEMORY_CACHE) >= _MAX_SVG_CACHE:
        _SVG_MEMORY_CACHE.pop(next(iter(_SVG_MEMORY_CACHE)))
    _SVG_MEMORY_CACHE[key] = svg_str


def latex_to_typst(expr: str) -> str:
    """Converts legacy LaTeX mathematical expressions to clean, native Typst syntax."""
    return convert_latex_math(expr)


def _prepare_typst_inputs(
    content: str,
    setup: str,
    preamble: Optional[str],
    is_math: bool,
    from_latex: bool = False,
) -> Tuple[str, str]:
    """Normalizes LaTeX macros, setup directives, and math block delimiters."""
    clean_content = content.strip()
    effective_setup = setup if setup else (preamble or "")
    if "\\" in effective_setup:
        effective_setup = re.sub(r"\\usepackage\{[^}]*\}", "", effective_setup)
        effective_setup = re.sub(r"\\[a-zA-Z]+(\{[^}]*\})?", "", effective_setup).strip()
    if is_math or from_latex:
        clean_content = latex_to_typst(clean_content)
    if is_math:
        has_outer = clean_content.startswith("$") and clean_content.endswith("$") and len(clean_content) >= 2
        if not has_outer and "$" not in clean_content:
            clean_content = f"$ {clean_content} $"
        elif has_outer and not clean_content.startswith("$ "):
            clean_content = f"$ {clean_content[1:-1].strip()} $"
    return clean_content, effective_setup


def _heal_typst_markup(current_content: str, err_msg: str) -> Optional[str]:
    """Applies one deterministic self-healing pass from a ``typst.TypstError`` message."""
    m_var = re.search(r"unknown variable:\s*([a-zA-Z0-9_]+)", err_msg)
    if m_var:
        bad_var = m_var.group(1)
        fixed = re.sub(rf"\\+{re.escape(bad_var)}", f' "{bad_var}" ', current_content)
        return re.sub(rf'(?<!["a-zA-Z0-9_\\]){re.escape(bad_var)}(?!["a-zA-Z0-9_])', f'"{bad_var}"', fixed)
    if "expected expression" in err_msg:
        return re.sub(r'(?<!["a-zA-Z0-9_])([a-zA-Z0-9_]+):', r'"\1:"', current_content)
    if "\\" in current_content:
        return re.sub(r"\\([a-zA-Z]+)", r' "\1" ', current_content)
    return None


def _compile_fallback_svg(
    raw_content: str,
    clean_content: str,
    last_err_msg: str,
    width_spec: str,
    base_size_pt: float,
    font_spec: str,
    font_arg: Any,
    cache_key: str,
) -> str:
    """Renders a safe vector text SVG when Typst math healing cannot recover."""
    print(f"[TYPST STUDIO WARNING] Formula '{raw_content[:60]}' could not be parsed: {last_err_msg}")
    print("[TYPST STUDIO WARNING] Engaging vector fallback to prevent render crash.")
    sanitized_text = re.sub(r"[\$\\]", "", clean_content).strip()
    typst_lit = '"' + sanitized_text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    fallback_doc = (
        f"#set page(width: {width_spec}, height: auto, margin: 0pt, fill: none)\n"
        f"#set text(size: {base_size_pt}pt)\n"
        f'{font_spec}#text(fill: rgb("FFAA44"), {typst_lit})\n'
    )
    try:
        svg_bytes = typst.compile(fallback_doc.encode("utf-8"), format="svg", font_paths=font_arg or [])
        fallback_str = svg_bytes.decode("utf-8")
        _store_svg_cache(cache_key, fallback_str)
        return fallback_str
    except (typst.TypstError, ValueError, RuntimeError):
        escaped_svg_text = html.escape(sanitized_text)
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="40"><text x="0" y="25" fill="#FFAA44" font-family="sans-serif" font-size="{base_size_pt}">{escaped_svg_text}</text></svg>'


def compile_typst(
    content: str,
    setup: str = "",
    is_math: bool = True,
    base_size_pt: float = 12.0,
    font: Optional[str] = None,
    page_width: Optional[str] = "auto",
    preamble: Optional[str] = None,
    from_latex: bool = False,
) -> str:
    """Compiles Typst mathematical expressions or rich documents directly to SVG XML in memory."""
    if not content.strip():
        return '<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0"></svg>'

    clean_content, effective_setup = _prepare_typst_inputs(content, setup, preamble, is_math, from_latex=from_latex)
    width_spec = page_width if page_width else "auto"
    primary_font = resolve_font_family_name(font) if font else "Inter"
    font_spec = (
        f'#set text(font: "{primary_font}")\n'
        if primary_font == "Noto Sans Devanagari"
        else f'#set text(font: ("{primary_font}", "Noto Sans Devanagari"))\n'
    )
    font_arg = [FONTS_DIR] if os.path.exists(FONTS_DIR) else []

    current_content = clean_content
    last_err_msg = ""
    cache_key = ""
    initial_cache_key = ""
    for attempt in range(5):
        typst_doc = (
            f"#set page(width: {width_spec}, height: auto, margin: 0pt, fill: none)\n"
            f"#set text(size: {base_size_pt}pt)\n"
            f"{font_spec}#set math.equation(block: true)\n"
            f'#set math.mat(delim: "[")\n#set math.vec(delim: "[")\n'
            f"{effective_setup}\n{current_content}\n"
        )
        cache_key = hashlib.sha256(typst_doc.encode("utf-8")).hexdigest()
        if attempt == 0:
            initial_cache_key = cache_key
        if cache_key in _SVG_MEMORY_CACHE:
            return _SVG_MEMORY_CACHE[cache_key]
        try:
            svg_bytes = typst.compile(typst_doc.encode("utf-8"), format="svg", font_paths=font_arg)
            svg_str = svg_bytes.decode("utf-8")
            _store_svg_cache(cache_key, svg_str)
            if initial_cache_key and initial_cache_key != cache_key:
                _store_svg_cache(initial_cache_key, svg_str)
            return svg_str
        except typst.TypstError as err:
            last_err_msg = str(err)
            healed = _heal_typst_markup(current_content, last_err_msg)
            if healed is None or healed == current_content:
                break
            current_content = healed

    return _compile_fallback_svg(content, clean_content, last_err_msg, width_spec, base_size_pt, font_spec, font_arg, initial_cache_key or cache_key)


def compile_pdf(source: str, font_paths: Optional[List[str]] = None, root: Optional[str] = None) -> bytes:
    """Compiles Typst markup directly to PDF bytes with autonomous variable/label self-healing."""
    paths = list(font_paths) if font_paths else ([FONTS_DIR] if os.path.exists(FONTS_DIR) else [])
    if os.path.exists(FONTS_DIR) and FONTS_DIR not in paths:
        paths.append(FONTS_DIR)
    compile_kw: Dict[str, Any] = {"format": "pdf", "font_paths": paths}
    if root is not None:
        compile_kw["root"] = root
    current_source = source
    healed_vars = set()
    for _ in range(6):
        try:
            return typst.compile(current_source.encode("utf-8"), **compile_kw)
        except typst.TypstError as err:
            err_msg = str(err)
            m_var = re.search(r"unknown variable:\s*([a-zA-Z0-9_]+)", err_msg)
            if m_var and m_var.group(1) not in healed_vars:
                bad_var = m_var.group(1)
                healed_vars.add(bad_var)
                current_source = f"#let {bad_var} = [{bad_var}]\n" + current_source
                continue
            m_lbl = re.search(r"label <([^>]+)> does not exist", err_msg)
            if m_lbl:
                bad_lbl = m_lbl.group(1)
                current_source = current_source.replace(f"<{bad_lbl}>", f"\\<{bad_lbl}\\>")
                continue
            raise
    return typst.compile(current_source.encode("utf-8"), **compile_kw)
