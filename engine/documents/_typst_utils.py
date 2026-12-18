"""Shared Typst escaping, contrast-safe color math, and sandboxed asset staging."""
from __future__ import annotations

import inspect
import os
import re
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Tuple
import typst

from engine.constants import FONTS_DIR
from engine.typesetting._latex_rules import strip_enclosing_dollars
from engine.typesetting.compiler import latex_to_typst

__all__ = [
    "_escape_typst",
    "accent_tint_expr",
    "backtick_fence",
    "escape_typst",
    "escape_typst_string",
    "is_dark_color",
    "muted_text_expr",
    "normalize_math_source",
    "rgb_hex",
    "stage_typst_compile",
]

_IMAGE_CALL_RE = re.compile(r'(?P<ctx>#figure\(\s*)?(?P<prefix>(?(ctx)image|#image)\(\s*)"(?P<path>(?:\\.|[^"])*)"')
_TYPST_ESCAPE_RE = re.compile(r'https?://(?=[^\s\[\]{}()<>"])|/\*|\*/|//|[\\#$\[\]`<>@_*~]')
_TYPST_LEADING_MARKER_RE = re.compile(r"^([ \t]*)(=+|[\-+])(?=\s|$)", flags=re.MULTILINE)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,})(.*)$")


def escape_typst(text: Any) -> str:
    """Escapes Typst markup metacharacters, comments, and leading block markers."""
    if text is None:
        return ""

    def _repl(match: re.Match) -> str:
        tok = match.group(0)
        if tok.startswith("http"):
            return tok
        if tok == "/*":
            return r"/\*"
        if tok == "*/":
            return r"\*/"
        if tok == "//":
            return r"\/\/"
        return "\\" + tok

    escaped = _TYPST_ESCAPE_RE.sub(_repl, str(text))
    return _TYPST_LEADING_MARKER_RE.sub(r"\1\\\2", escaped)


_escape_typst = escape_typst


def escape_typst_string(text: Any) -> str:
    """Escapes backslashes and quotes for embedding inside a Typst ``"..."`` string literal."""
    if text is None:
        return ""
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _parse_rgb_channels(val: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    """Parses a hex string or RGB sequence into clamped ``(r, g, b)`` integers in ``[0, 255]``."""
    if isinstance(val, str):
        h = val.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) >= 6:
            try:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            except ValueError:
                pass
        return default
    if isinstance(val, (tuple, list)) and len(val) >= 3:
        return (
            max(0, min(255, int(round(val[0])))),
            max(0, min(255, int(round(val[1])))),
            max(0, min(255, int(round(val[2])))),
        )
    return default


def rgb_hex(val: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> str:
    """Converts an RGB tuple or hex string into a normalized ``#rrggbb`` string."""
    r, g, b = _parse_rgb_channels(val, default=default)
    return f"#{r:02x}{g:02x}{b:02x}"


def is_dark_color(val: Any) -> bool:
    """Returns True when relative BT.709 luminance of ``val`` is dark (``< 128``)."""
    r, g, b = _parse_rgb_channels(val)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum < 128.0


def muted_text_expr(text_hex: str, bg_hex: str, amount_pct: int = 28) -> str:
    """Returns a Typst color expression muting ``text_hex`` cleanly against dark or light ``bg_hex``."""
    pct = max(5, min(75, int(amount_pct)))
    if is_dark_color(bg_hex):
        return f'color.mix((rgb("{text_hex}"), {100 - pct}%), (rgb("{bg_hex}"), {pct}%))'
    return f'rgb("{text_hex}").lighten({pct}%)'


def accent_tint_expr(accent_hex: str, bg_hex: str, dark_mix_pct: int = 22, light_lighten_pct: int = 80) -> str:
    """Returns a Typst surface tint expression that keeps light/white text legible on dark themes."""
    if is_dark_color(bg_hex):
        pct = max(5, min(60, int(dark_mix_pct)))
        return f'color.mix((rgb("{accent_hex}"), {pct}%), (rgb("{bg_hex}"), {100 - pct}%))'
    return f'rgb("{accent_hex}").lighten({max(10, min(95, int(light_lighten_pct)))}%)'


def backtick_fence(code: str) -> str:
    """Returns a backtick fence string longer than any backtick run present in ``code``."""
    runs = re.findall(r"`+", str(code or ""))
    longest = max((len(r) for r in runs), default=0)
    return "`" * max(3, longest + 1)


def normalize_math_source(equation: Any) -> str:
    """Strips outer ``$`` / ``$$`` wrappers and converts LaTeX macros and braces when present."""
    raw = str(equation or "").strip()
    eq = strip_enclosing_dollars(raw)
    if "\\" in eq or re.search(r"[_^]\s*\{", eq):
        eq = strip_enclosing_dollars(latex_to_typst(eq))
    return eq


def _find_closing_paren(text: str, open_idx: int) -> int:
    """Finds the matching ``)`` for ``text[open_idx] == '('``, respecting quoted strings."""
    depth = 0
    in_str = False
    escape = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _transform_outside_fences(src: str, fn: Callable[[str], str]) -> str:
    """Applies ``fn`` only to Typst text outside fenced backtick raw blocks."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    plain_buf: List[str] = []
    close_fence: str = ""

    for line in lines:
        stripped = line.rstrip("\r\n")
        if close_fence:
            out.append(line)
            if stripped.strip() == close_fence or (
                stripped.lstrip().startswith(close_fence) and stripped.lstrip()[len(close_fence):].strip() == ""
            ):
                close_fence = ""
            continue
        m = _FENCE_OPEN_RE.match(stripped)
        if m:
            if plain_buf:
                out.append(fn("".join(plain_buf)))
                plain_buf.clear()
            fence = m.group(1)
            if fence not in m.group(2):
                close_fence = fence
            out.append(line)
        else:
            plain_buf.append(line)

    if plain_buf:
        out.append(fn("".join(plain_buf)))
    return "".join(out)


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Returns True if ``fn`` explicitly accepts ``name`` or ``**kwargs``."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def stage_typst_compile(typst_src: str, compile_fn: Callable[..., Any], **compile_kwargs: Any) -> Any:
    """
    Stages any local ``#?image("...")`` files outside fenced code blocks into a temporary
    Typst compilation root, rewriting found paths and replacing missing ones with placeholders.
    """
    with tempfile.TemporaryDirectory() as stage_dir:
        staged_map: Dict[str, str] = {}
        counter = 0

        def _rewrite_segment(seg: str) -> str:
            nonlocal counter
            out_parts: List[str] = []
            cursor = 0
            while True:
                match = _IMAGE_CALL_RE.search(seg, cursor)
                if match is None:
                    out_parts.append(seg[cursor:])
                    break
                out_parts.append(seg[cursor:match.start()])
                ctx = match.group("ctx") or ""
                prefix = match.group("prefix")
                raw_lit = match.group("path")
                n_bs = 0
                pos = match.start() - 1
                while pos >= 0 and seg[pos] == "\\":
                    n_bs += 1
                    pos -= 1
                if n_bs % 2 == 1:
                    out_parts.append(match.group(0))
                    cursor = match.end()
                    continue
                unescaped = raw_lit.replace(r"\"", '"').replace("\\\\", "\\")
                if unescaped in staged_map:
                    rel = staged_map[unescaped]
                    out_parts.append(f'{ctx}{prefix}"{rel}"')
                    cursor = match.end()
                    continue
                cand = unescaped
                if not os.path.exists(cand):
                    cand = unescaped.replace("/", os.sep)
                if os.path.isfile(cand):
                    ext = os.path.splitext(cand)[1] or ".bin"
                    rel = f"_staged_{counter}{ext}"
                    counter += 1
                    shutil.copy2(cand, os.path.join(stage_dir, rel))
                    staged_map[unescaped] = rel
                    out_parts.append(f'{ctx}{prefix}"{rel}"')
                    cursor = match.end()
                    continue
                open_paren = match.start("prefix") + prefix.index("(")
                close_paren = _find_closing_paren(seg, open_paren)
                print(f"[!] Warning: Image file not found for Typst embed: {unescaped!r}")
                if close_paren != -1:
                    hash_pfx = "#" if prefix.lstrip().startswith("#") else ""
                    fname = escape_typst(os.path.basename(unescaped) or unescaped)
                    out_parts.append(
                        f"{ctx}{hash_pfx}rect(width: 80%, inset: 12pt, radius: 4pt, stroke: 0.8pt + luma(160))"
                        f"[#align(center)[#text(size: 9pt, fill: luma(110))[Missing image: {fname}]]]"
                    )
                    cursor = close_paren + 1
                else:
                    out_parts.append(match.group(0))
                    cursor = match.end()
            return "".join(out_parts)

        rewritten = _transform_outside_fences(typst_src, _rewrite_segment)
        if _accepts_kwarg(compile_fn, "root"):
            return compile_fn(rewritten, root=stage_dir, **compile_kwargs)
        if not staged_map:
            return compile_fn(rewritten, **compile_kwargs)
        kw = dict(compile_kwargs)
        if "font_paths" not in kw:
            kw["font_paths"] = [FONTS_DIR] if os.path.exists(FONTS_DIR) else []
        kw.setdefault("format", "pdf")
        return typst.compile(rewritten.encode("utf-8"), root=stage_dir, **kw)
