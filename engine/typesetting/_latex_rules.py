"""LaTeX-to-Typst translation tables and regex rewrite helpers."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

__all__ = [
    "GREEK_AND_SYMBOLS",
    "KNOWN_MATH_NAMES",
    "MATH_FUNCTIONS",
    "NAMED_COLORS",
    "convert_latex_math",
    "strip_enclosing_dollars",
]

MATH_FUNCTIONS: Set[str] = {
    "sin", "cos", "tan", "sec", "csc", "cot",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "ln", "log", "exp", "det", "gcd", "min", "max", "sup", "inf",
    "lim", "liminf", "limsup", "arg", "deg", "dim", "hom", "ker",
    "mod", "root", "sqrt", "binom", "mat", "cases", "vec",
    "arrow", "hat", "bar", "dot", "ddot", "tilde", "overline", "underline",
    "overbrace", "underbrace", "bb", "cal", "frak", "sans", "mono", "bold", "italic", "upright",
    "floor", "ceil", "chevron.l", "chevron.r",
    "dif", "integral", "integral.double", "integral.triple", "integral.cont",
    "sum", "product", "product.co", "text", "fill", "rgb",
    "and", "or", "not", "in", "subset", "union", "inter",
    "delim", "augment", "gap", "none",
    "thin", "med", "thick", "quad", "wide",
}

NAMED_COLORS: Dict[str, str] = {
    "red": "FF4444", "green": "44FF44", "blue": "4488FF", "cyan": "00FFFF",
    "magenta": "FF00FF", "yellow": "FFFF00", "white": "FFFFFF", "black": "000000",
    "orange": "FFA500", "purple": "A020F0", "gray": "888888", "grey": "888888",
    "teal": "008080", "gold": "FFD700", "pink": "FFC0CB", "lime": "32CD32",
    "navy": "000080", "violet": "EE82EE", "brown": "A52A2A",
}

GREEK_AND_SYMBOLS: Dict[str, str] = {
    r"\\Delta": "Delta", r"\\Gamma": "Gamma", r"\\Theta": "Theta",
    r"\\Lambda": "Lambda", r"\\Xi": "Xi", r"\\Pi": "Pi",
    r"\\Sigma": "Sigma", r"\\Phi": "Phi", r"\\Psi": "Psi", r"\\Omega": "Omega",
    r"\\alpha": "alpha", r"\\beta": "beta", r"\\gamma": "gamma",
    r"\\delta": "delta", r"\\epsilon": "epsilon", r"\\zeta": "zeta",
    r"\\eta": "eta", r"\\theta": "theta", r"\\iota": "iota",
    r"\\kappa": "kappa", r"\\lambda": "lambda", r"\\mu": "mu",
    r"\\nu": "nu", r"\\xi": "xi", r"\\pi": "pi",
    r"\\rho": "rho", r"\\sigma": "sigma", r"\\tau": "tau",
    r"\\upsilon": "upsilon", r"\\phi": "phi", r"\\chi": "chi",
    r"\\psi": "psi", r"\\omega": "omega",
    r"\\nabla": "nabla", r"\\partial": "partial", r"\\varepsilon": "epsilon",
    r"\\hbar": "planck", r"\\ell": "ell", r"\\Re": "Re", r"\\Im": "Im",
    r"\\dagger": "dagger",
    r"\\times": "times", r"\\cdot": "dot", r"\\pm": "plus.minus", r"\\mp": "minus.plus",
    r"\\infty": "infinity", r"\\neq": "!=", r"\\ne": "!=", r"\\leq": "<=", r"\\le": "<=",
    r"\\geq": ">=", r"\\ge": ">=", r"\\approx": "approx", r"\\equiv": "equiv",
    r"\\sim": "tilde", r"\\simeq": "tilde.equiv", r"\\cong": "tilde.equiv",
    r"\\propto": "prop", r"\\parallel": "parallel", r"\\perp": "bot",
    r"\\implies": "==>", r"\\iff": "<==>", r"\\to": "->", r"\\gets": "<-",
    r"\\longrightarrow": "-->", r"\\longleftarrow": "<--",
    r"\\Rightarrow": "=>", r"\\Leftarrow": "arrow.l.double", r"\\Longrightarrow": "==>", r"\\Longleftarrow": "<==",
    r"\\rightarrow": "->", r"\\leftarrow": "<-", r"\\leftrightarrow": "<->", r"\\longleftrightarrow": "<-->",
    r"\\uparrow": "arrow.t", r"\\downarrow": "arrow.b",
    r"\\mapsto": "|->", r"\\therefore": "therefore", r"\\because": "because",
    r"\\triangle": "triangle",
    r"\\not\s*\\in": "in.not", r"\\notin": "in.not", r"\\in": "in",
    r"\\subset": "subset", r"\\subseteq": "subset.eq",
    r"\\supset": "supset", r"\\supseteq": "supset.eq",
    r"\\cup": "union", r"\\cap": "inter", r"\\setminus": "without",
    r"\\emptyset": "emptyset", r"\\varnothing": "emptyset",
    r"\\mid": "|", r"\\forall": "forall", r"\\exists": "exists",
    r"\\land": "and", r"\\lor": "or", r"\\neg": "not",
    r"\\sin": "sin", r"\\cos": "cos", r"\\tan": "tan",
    r"\\sec": "sec", r"\\csc": "csc", r"\\cot": "cot",
    r"\\arcsin": "arcsin", r"\\arccos": "arccos", r"\\arctan": "arctan",
    r"\\sinh": "sinh", r"\\cosh": "cosh", r"\\tanh": "tanh",
    r"\\ln": "ln", r"\\log": "log", r"\\exp": "exp",
    r"\\det": "det", r"\\gcd": "gcd", r"\\deg": "deg",
    r"\\quad": "  ", r"\\qquad": "    ",
    r"\\dots": "dots", r"\\ldots": "dots.h", r"\\cdots": "dots.c",
    r"\\vdots": "dots.v", r"\\ddots": "dots.down",
    r"\\circ": "circle.small", r"\\bullet": "bullet",
}

KNOWN_MATH_NAMES: Set[str] = MATH_FUNCTIONS.union(GREEK_AND_SYMBOLS.values())

_PREAMBLE_DELIM_SUBS: Tuple[Tuple[str, str], ...] = (
    (r"\\usepackage\{[^}]*\}", ""),
    (r"\\(?:v|h)?phantom\{[^}]*\}", ""),
    (r"\\raisebox\{[^}]*\}\{([^}]*)\}", r"\1"),
    (r"\\m?kern\s*[-+]?[0-9.]+(?:mu|pt|em|ex)?", ""),
    (r"\\(?:h|v)space\*?\{[^}]*\}", ""),
    (r"\\(?:math)?strut", ""),
    (r"\\(?:display|text|script|scriptscript)style", ""),
    (r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge)\b", ""),
    (r"~", " "),
    (r"(?<!\\)\\ ", " "),
    (r"(?<!\\)\\;", " thick "),
    (r"(?<!\\)\\:", " med "),
    (r"(?<!\\)\\,", " thin "),
    (r"(?<!\\)\\!", ""),
    (r"\\pmod\{([^}]*)\}", r' "(mod \1)" '),
    (r"\\b?mod\b", " mod "),
    (r"\\left\(", "("), (r"\\right\)", ")"),
    (r"\\left\[", "["), (r"\\right\]", "]"),
    (r"\\left\\\{", "{"), (r"\\right\\\}", "}"),
    (r"\\left\|", "|"), (r"\\right\|", "|"),
    (r"\\(?:left\\)?langle", " chevron.l "), (r"\\(?:right\\)?rangle", " chevron.r "),
    (r"\\lfloor", " floor("), (r"\\rfloor", ") "),
    (r"\\lceil", " ceil("), (r"\\rceil", ") "),
    (r"\\\|", " || "),
    (r"\\mathbb\{([a-zA-Z]+)\}", r"bb(\1)"),
    (r"\\(?:mathcal|mathscr)\{([a-zA-Z]+)\}", r"cal(\1)"),
    (r"\\mathfrak\{([a-zA-Z]+)\}", r"frak(\1)"),
    (r"\\mathsf\{([a-zA-Z]+)\}", r"sans(\1)"),
    (r"\\mathtt\{([a-zA-Z]+)\}", r"mono(\1)"),
    (r"\\(?:d|t)?binom\{([^}]*)\}\{([^}]*)\}", r"binom(\1, \2)"),
)

_POST_FRAC_SUBS: Tuple[Tuple[str, str], ...] = (
    (r"\\limsup(?![a-zA-Z])", "limsup"),
    (r"\\liminf(?![a-zA-Z])", "liminf"),
    (r"\\lim(?![a-zA-Z])", "lim"),
    (r"\\max(?![a-zA-Z])", "max"),
    (r"\\min(?![a-zA-Z])", "min"),
    (r"\\sup(?![a-zA-Z])", "sup"),
    (r"\\inf(?![a-zA-Z])", "inf"),
    (r"\\int(?![a-zA-Z])", "integral"),
    (r"\\iint(?![a-zA-Z])", "integral.double"),
    (r"\\iiint(?![a-zA-Z])", "integral.triple"),
    (r"\\oint(?![a-zA-Z])", "integral.cont"),
    (r"\\sum(?![a-zA-Z])", "sum"),
    (r"\\prod(?![a-zA-Z])", "product"),
    (r"\\coprod(?![a-zA-Z])", "product.co"),
)

_UNARY_MATH_MACROS: Tuple[Tuple[str, str], ...] = (
    (r"\vec", "arrow"),
    (r"\hat", "hat"),
    (r"\bar", "bar"),
    (r"\dot", "dot"),
    (r"\ddot", "ddot"),
    (r"\tilde", "tilde"),
    (r"\overline", "overline"),
    (r"\underline", "underline"),
    (r"\overbrace", "overbrace"),
    (r"\underbrace", "underbrace"),
)


def strip_enclosing_dollars(expr: str) -> str:
    """Strips balanced leading/trailing ``$`` or ``$$`` math delimiters."""
    s = expr.strip()
    while (s.startswith("$$") and s.endswith("$$") and len(s) >= 4) or (
        s.startswith("$") and s.endswith("$") and len(s) >= 2
    ):
        s = s[2:-2].strip() if s.startswith("$$") and s.endswith("$$") else s[1:-1].strip()
    return s


def _convert_color_hex(hex_code: str, body: str) -> str:
    """Converts LaTeX HTML color tags into Typst ``#text(fill: rgb(...))[$...$]``."""
    inner = convert_latex_math(body.strip())
    return f'#text(fill: rgb("{hex_code.upper()}"))[${inner}$]'


def _convert_color_named(color_name: str, body: str) -> str:
    """Converts named LaTeX color tags into Typst ``#text(fill: rgb(...))[$...$]``."""
    hex_code = NAMED_COLORS.get(color_name.lower(), "FFFFFF")
    inner = convert_latex_math(body.strip())
    return f'#text(fill: rgb("{hex_code}"))[${inner}$]'


def _convert_bold_text(body: str) -> str:
    """Converts ``\\textbf{...}`` to Typst ``bold(...)``."""
    txt = body.replace(r"\ ", " ").strip()
    if txt.startswith('"') and txt.endswith('"'):
        txt = txt[1:-1]
    return f' bold("{txt}") '


def _convert_mathbf_text(body: str) -> str:
    """Converts ``\\mathbf{...}`` to Typst ``bold(...)``."""
    txt = body.strip()
    return f" bold({txt}) " if re.match(r"^[a-zA-Z0-9]+$", txt) else f' bold("{txt}") '


def _convert_literal_text(body: str) -> str:
    """Converts ``\\mathrm`` / ``\\text*`` macros to Typst string literals."""
    txt = body.replace(r"\ ", " ").replace("\\", "").strip()
    if txt.startswith('"') and txt.endswith('"'):
        txt = txt[1:-1]
    return f'"{txt}"'


def _convert_matrix(match: re.Match, delim: str = "[") -> str:
    """Converts LaTeX matrix environments to Typst ``mat(...)`` syntax."""
    rows = [r.strip() for r in re.split(r"\\\\", match.group(1).strip()) if r.strip()]
    typst_rows = [", ".join(c.strip() for c in row.split("&")) for row in rows]
    delim_arg = "" if delim == "[" else ("delim: #none, " if delim == "none" else f'delim: "{delim}", ')
    return f"mat({delim_arg}{'; '.join(typst_rows)})"


def _extract_brace_group(text: str, start_pos: int) -> Optional[Tuple[str, int]]:
    """Extracts an immediately adjacent (modulo whitespace) brace-balanced ``{...}`` group."""
    p_open = start_pos
    while p_open < len(text) and text[p_open].isspace():
        p_open += 1
    if p_open >= len(text) or text[p_open] != "{":
        return None
    depth, pos = 1, p_open + 1
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return (text[p_open + 1:pos - 1], pos) if depth == 0 else None


def _resolve_fracs(text: str) -> str:
    """Recursively converts LaTeX ``\\frac`` variants into Typst division."""
    for cmd in (r"\frac", r"\dfrac", r"\cfrac", r"\tfrac"):
        idx = 0
        while True:
            pos = text.find(cmd, idx)
            if pos == -1:
                break
            g1 = _extract_brace_group(text, pos + len(cmd))
            g2 = _extract_brace_group(text, g1[1]) if g1 is not None else None
            if g1 is None or g2 is None:
                idx = pos + len(cmd)
                continue
            sub = f"({_resolve_fracs(g1[0])}) / ({_resolve_fracs(g2[0])})"
            text = text[:pos] + sub + text[g2[1]:]
            idx = pos + len(sub)
    return text


def _resolve_sqrts(text: str) -> str:
    """Recursively converts brace-balanced ``\\sqrt[n]{...}`` and ``\\sqrt{...}`` to Typst."""
    idx = 0
    while True:
        pos = text.find(r"\sqrt", idx)
        if pos == -1:
            break
        after = pos + 5
        if after < len(text) and text[after].isalpha():
            idx = after
            continue
        cur = after
        while cur < len(text) and text[cur].isspace():
            cur += 1
        degree = None
        if cur < len(text) and text[cur] == "[":
            end_br = text.find("]", cur + 1)
            if end_br != -1:
                degree = _resolve_sqrts(text[cur + 1:end_br].strip())
                cur = end_br + 1
        g = _extract_brace_group(text, cur)
        if g is None:
            idx = after
            continue
        inner = _resolve_sqrts(g[0])
        sub = f"root({degree}, {inner})" if degree is not None else f"sqrt({inner})"
        text = text[:pos] + sub + text[g[1]:]
        idx = pos + len(sub)
    return text


def _resolve_unary_macros(text: str) -> str:
    """Converts brace-balanced accent and over/under macros to Typst function calls."""
    for tex_cmd, typ_fn in _UNARY_MATH_MACROS:
        idx = 0
        while True:
            pos = text.find(tex_cmd, idx)
            if pos == -1:
                break
            after = pos + len(tex_cmd)
            if after < len(text) and text[after].isalpha():
                idx = after
                continue
            g = _extract_brace_group(text, after)
            if g is None:
                idx = after
                continue
            sub = f" {typ_fn}({_resolve_unary_macros(g[0])}) "
            text = text[:pos] + sub + text[g[1]:]
            idx = pos + len(sub)
    return text


def _resolve_sub_super_braces(text: str) -> str:
    """Converts brace-balanced LaTeX subscripts ``_{...}`` and superscripts ``^{...}`` into ``_(...)`` and ``^(...)``."""
    i = 0
    out: List[str] = []
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("_", "^") and not (i > 0 and text[i - 1] == "\\"):
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "{":
                g = _extract_brace_group(text, j)
                if g is not None:
                    inner = _resolve_sub_super_braces(g[0].strip())
                    out.append(f"{ch}({inner})")
                    i = g[1]
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def _replace_text_cmd_braced(text: str, pattern: str, formatter: Any) -> str:
    """Replaces ``\\cmd{...}`` with brace-balanced body handling."""
    regex = re.compile(pattern)
    idx = 0
    while True:
        m = regex.search(text, idx)
        if not m:
            break
        # Backtrack opening brace inside match
        brace_pos = text.find("{", m.end() - 1)
        g = _extract_brace_group(text, brace_pos)
        if g is None:
            idx = m.end()
            continue
        sub = formatter(g[0])
        text = text[:m.start()] + sub + text[g[1]:]
        idx = m.start() + len(sub)
    return text


def _extract_color_spans(s: str, color_spans: List[str]) -> str:
    """Extracts LaTeX color commands with balanced braces into opaque sentinels."""
    def _push(rendered: str) -> str:
        tok = f"\x01#{len(color_spans)}#\x01"
        color_spans.append(rendered)
        return tok

    # \color[HTML]{HEX}{body}
    idx = 0
    pat_html = re.compile(r"\\color\[HTML\]\{([0-9a-fA-F]{6})\}\s*\{")
    while True:
        m = pat_html.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.end() - 1)
        if g is None:
            idx = m.end()
            continue
        tok = _push(_convert_color_hex(m.group(1), g[0]))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)

    # {\color[HTML]{HEX} body}
    idx = 0
    pat_html_blk = re.compile(r"\{\s*\\color\[HTML\]\{([0-9a-fA-F]{6})\}\s*")
    while True:
        m = pat_html_blk.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.start())
        if g is None:
            idx = m.end()
            continue
        body_start = m.end() - m.start() - 1
        body = g[0][body_start:]
        tok = _push(_convert_color_hex(m.group(1), body))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)

    # \textcolor{#HEX}{body}
    idx = 0
    pat_tc_hex = re.compile(r"\\textcolor\{#([0-9a-fA-F]{6})\}\s*\{")
    while True:
        m = pat_tc_hex.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.end() - 1)
        if g is None:
            idx = m.end()
            continue
        tok = _push(_convert_color_hex(m.group(1), g[0]))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)

    # {\color{#HEX} body}
    idx = 0
    pat_hex_blk = re.compile(r"\{\s*\\color\{#([0-9a-fA-F]{6})\}\s*")
    while True:
        m = pat_hex_blk.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.start())
        if g is None:
            idx = m.end()
            continue
        body_start = m.end() - m.start() - 1
        body = g[0][body_start:]
        tok = _push(_convert_color_hex(m.group(1), body))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)

    # \textcolor{name}{body}
    idx = 0
    pat_tc = re.compile(r"\\textcolor\{([a-zA-Z]+)\}\s*\{")
    while True:
        m = pat_tc.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.end() - 1)
        if g is None:
            idx = m.end()
            continue
        tok = _push(_convert_color_named(m.group(1), g[0]))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)

    # {\color{name} body}
    idx = 0
    pat_nc_blk = re.compile(r"\{\s*\\color\{([a-zA-Z]+)\}\s*")
    while True:
        m = pat_nc_blk.search(s, idx)
        if not m:
            break
        g = _extract_brace_group(s, m.start())
        if g is None:
            idx = m.end()
            continue
        body_start = m.end() - m.start() - 1
        body = g[0][body_start:]
        tok = _push(_convert_color_named(m.group(1), body))
        s = s[:m.start()] + tok + s[g[1]:]
        idx = m.start() + len(tok)
    return s


def _quote_word_match(m: re.Match) -> str:
    """Quotes unknown multi-letter identifiers so Typst renders them cleanly."""
    w = m.group(0)
    return w if (w.lower() in KNOWN_MATH_NAMES or w in KNOWN_MATH_NAMES) else f'"{w}"'


def _quote_words_in_segment(seg: str) -> str:
    """Quotes bare multi-character tokens in a non-string segment while preserving any ``#text(...)`` calls."""
    if "#text(" in seg:
        out: List[str] = []
        pos = 0
        for m in re.finditer(r"#text\([^)]*\)\[[^\]]*\]", seg):
            if m.start() > pos:
                out.append(re.sub(r"(?<![\\a-zA-Z.])([a-zA-Z]{2,}(?:\.[a-zA-Z]+)*)\b", _quote_word_match, seg[pos:m.start()]))
            out.append(m.group(0))
            pos = m.end()
        if pos < len(seg):
            out.append(re.sub(r"(?<![\\a-zA-Z.])([a-zA-Z]{2,}(?:\.[a-zA-Z]+)*)\b", _quote_word_match, seg[pos:]))
        return "".join(out)
    return re.sub(r"(?<![\\a-zA-Z.])([a-zA-Z]{2,}(?:\.[a-zA-Z]+)*)\b", _quote_word_match, seg)


def _convert_cases(match: re.Match) -> str:
    """Converts LaTeX ``cases`` environments to Typst ``cases(...)`` syntax."""
    rows = [r.strip() for r in re.split(r"\\\\", match.group(1).strip()) if r.strip()]
    return f"cases({', '.join(rows)})"


def _apply_matrix_and_env_conversions(s: str, color_spans: Optional[List[str]] = None) -> str:
    """Rewrites LaTeX colors, text styles, matrices, cases, and aligned blocks."""
    if color_spans is not None:
        s = _extract_color_spans(s, color_spans)
    s = _replace_text_cmd_braced(s, r"\\textbf\s*\{", _convert_bold_text)
    s = _replace_text_cmd_braced(s, r"\\mathbf\s*\{", _convert_mathbf_text)
    s = _replace_text_cmd_braced(s, r"\\mathit\s*\{", lambda b: f'italic("{b.strip()}")')
    s = _replace_text_cmd_braced(s, r"\\mathrm\s*\{", _convert_literal_text)
    s = _replace_text_cmd_braced(s, r"\\text(?:normal|rm|sf|tt|up|it)?\s*\{", _convert_literal_text)
    for env, delim in (("bmatrix", "["), ("pmatrix", "("), ("matrix", "none"), ("vmatrix", "|"), ("Bmatrix", "{")):
        s = re.sub(rf"\\begin\{{{env}\}}(.*?)\\end\{{{env}\}}", lambda m, d=delim: _convert_matrix(m, d), s, flags=re.DOTALL)
    s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", _convert_cases, s, flags=re.DOTALL)
    s = re.sub(
        r"\\begin\{(?:aligned|align\*?|split|gather\*?|equation\*?)\}(.*?)\\end\{(?:aligned|align\*?|split|gather\*?|equation\*?)\}",
        lambda m: re.sub(r"\\\\(?:\[[^\]]*\])?", r" \\ ", m.group(1).strip()),
        s,
        flags=re.DOTALL,
    )
    return re.sub(r"\\\\(?:\[[^\]]*\])?", r" \\ ", s)


def convert_latex_math(expr: str) -> str:
    """Translates a LaTeX math string into native Typst markup."""
    if not expr:
        return ""
    s = strip_enclosing_dollars(expr)
    for pattern, repl in _PREAMBLE_DELIM_SUBS:
        s = re.sub(pattern, repl, s)
    color_spans: List[str] = []
    s = _apply_matrix_and_env_conversions(s, color_spans=color_spans)
    s = _resolve_fracs(s)
    s = _resolve_sqrts(s)
    s = _resolve_unary_macros(s)
    s = _resolve_sub_super_braces(s)
    for pattern, repl in _POST_FRAC_SUBS:
        s = re.sub(pattern, repl, s)
    for tex, typ in GREEK_AND_SYMBOLS.items():
        s = re.sub(tex + r"(?![a-zA-Z])", f" {typ} ", s)
    parts = s.split('"')
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<![_a-zA-Z.])d([txyzsr])(?![a-zA-Z])", r"dif \1", parts[i])
        parts[i] = _quote_words_in_segment(parts[i])
    s = '"'.join(parts)
    s = re.sub(r"\\(?:left|right)(?:\.|(?![a-zA-Z]))", "", s)
    s = re.sub(r"\\([a-zA-Z]+)", r' "\1" ', s)
    for idx, span in enumerate(color_spans):
        s = s.replace(f"\x01#{idx}#\x01", span)
    return s.replace(r"\{", "{").replace(r"\}", "}").strip()
