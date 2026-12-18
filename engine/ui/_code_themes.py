"""Syntax-highlighting theme palettes and Pygments tokenization helpers for `CodeBlock`."""

from typing import Dict, Any, Tuple, List

try:
    from pygments.lexers import get_lexer_by_name, guess_lexer, TextLexer
    from pygments.token import Token
    from pygments.util import ClassNotFound
    _HAS_PYGMENTS = True
except ImportError:
    _HAS_PYGMENTS = False
    ClassNotFound = ValueError  # type: ignore[assignment,misc]


ONEDARK_THEME: Dict[str, Any] = {
    "name": "onedark",
    "background": (40, 44, 52, 245),
    "header_bg": (33, 37, 43, 250),
    "border": (68, 77, 94, 255),
    "glow": (97, 175, 239),
    "text": (171, 178, 191),
    "keyword": (198, 120, 221),
    "function": (97, 175, 239),
    "class_name": (229, 192, 123),
    "string": (152, 195, 121),
    "number": (209, 154, 102),
    "comment": (92, 99, 112),
    "operator": (86, 182, 194),
    "punctuation": (171, 178, 191),
    "builtin": (229, 192, 123),
    "decorator": (97, 175, 239),
    "gutter_num": (92, 99, 112),
    "gutter_active": (250, 252, 255),
    "highlight_bg": (56, 68, 92, 150),
    "highlight_accent": (97, 175, 239),
    "cursor": (97, 175, 239),
    "badge_bg": (48, 54, 65, 220),
    "badge_text": (152, 195, 121),
}

DRACULA_THEME: Dict[str, Any] = {
    "name": "dracula",
    "background": (40, 42, 54, 245),
    "header_bg": (30, 32, 42, 250),
    "border": (68, 71, 90, 255),
    "glow": (189, 147, 249),
    "text": (248, 248, 242),
    "keyword": (255, 121, 198),
    "function": (80, 250, 123),
    "class_name": (139, 233, 253),
    "string": (241, 250, 140),
    "number": (189, 147, 249),
    "comment": (98, 114, 164),
    "operator": (255, 121, 198),
    "punctuation": (248, 248, 242),
    "builtin": (139, 233, 253),
    "decorator": (255, 184, 108),
    "gutter_num": (98, 114, 164),
    "gutter_active": (255, 121, 198),
    "highlight_bg": (68, 71, 90, 160),
    "highlight_accent": (255, 121, 198),
    "cursor": (255, 121, 198),
    "badge_bg": (50, 53, 68, 220),
    "badge_text": (139, 233, 253),
}

GITHUB_DARK_THEME: Dict[str, Any] = {
    "name": "github-dark",
    "background": (13, 17, 23, 245),
    "header_bg": (22, 27, 34, 250),
    "border": (48, 54, 61, 255),
    "glow": (88, 166, 255),
    "text": (201, 209, 217),
    "keyword": (255, 123, 114),
    "function": (210, 168, 255),
    "class_name": (255, 166, 87),
    "string": (165, 214, 255),
    "number": (121, 192, 255),
    "comment": (139, 148, 158),
    "operator": (255, 123, 114),
    "punctuation": (201, 209, 217),
    "builtin": (121, 192, 255),
    "decorator": (210, 168, 255),
    "gutter_num": (110, 118, 129),
    "gutter_active": (240, 246, 252),
    "highlight_bg": (56, 139, 253, 50),
    "highlight_accent": (88, 166, 255),
    "cursor": (88, 166, 255),
    "badge_bg": (33, 38, 45, 220),
    "badge_text": (88, 166, 255),
}

MONOKAI_THEME: Dict[str, Any] = {
    "name": "monokai",
    "background": (39, 40, 34, 245),
    "header_bg": (30, 31, 26, 250),
    "border": (68, 68, 58, 255),
    "glow": (249, 38, 114),
    "text": (248, 248, 242),
    "keyword": (249, 38, 114),
    "function": (166, 226, 46),
    "class_name": (102, 217, 239),
    "string": (230, 219, 116),
    "number": (174, 129, 255),
    "comment": (117, 113, 94),
    "operator": (249, 38, 114),
    "punctuation": (248, 248, 242),
    "builtin": (102, 217, 239),
    "decorator": (253, 151, 31),
    "gutter_num": (144, 144, 130),
    "gutter_active": (249, 38, 114),
    "highlight_bg": (73, 72, 62, 150),
    "highlight_accent": (249, 38, 114),
    "cursor": (248, 248, 240),
    "badge_bg": (49, 50, 42, 220),
    "badge_text": (166, 226, 46),
}

CODE_THEMES: Dict[str, Dict[str, Any]] = {
    "onedark": ONEDARK_THEME,
    "one-dark": ONEDARK_THEME,
    "dracula": DRACULA_THEME,
    "github-dark": GITHUB_DARK_THEME,
    "github": GITHUB_DARK_THEME,
    "monokai": MONOKAI_THEME,
}


def resolve_token_color(tok_type, theme: Dict[str, Any]) -> Tuple[int, int, int]:
    """Maps a Pygments token type to the active theme color."""
    if not _HAS_PYGMENTS:
        return theme["text"][:3]
    token_checks = (
        (Token.Comment, "comment"),
        (Token.String, "string"),
        (Token.Keyword, "keyword"),
        (Token.Name.Function, "function"),
        (Token.Name.Class, "class_name"),
        (Token.Name.Decorator, "decorator"),
        (Token.Name.Builtin, "builtin"),
        (Token.Number, "number"),
        (Token.Operator, "operator"),
        (Token.Punctuation, "punctuation"),
    )
    for tok_group, key in token_checks:
        if tok_type in tok_group:
            return theme[key][:3]
    return theme["text"][:3]


def tokenize_source_code(code: str, lang: str) -> Tuple[List[str], List[List[Tuple[Any, str]]], int]:
    """Tokenizes `code` into per-line token spans alongside raw lines and total character budget."""
    raw_lines = code.splitlines() or [""]
    if _HAS_PYGMENTS:
        try:
            lexer = get_lexer_by_name(lang, stripnl=False)
        except ClassNotFound:
            try:
                lexer = guess_lexer(code)
            except ClassNotFound:
                lexer = TextLexer(stripnl=False)
        tokens = list(lexer.get_tokens(code))
    else:
        tokens = [(None, code)]

    lines: List[List[Tuple[Any, str]]] = [[]]
    for tok_type, text in tokens:
        while "\n" in text:
            part, text = text.split("\n", 1)
            if part:
                lines[-1].append((tok_type, part))
            lines.append([])
        if text:
            lines[-1].append((tok_type, text))

    while len(lines) > len(raw_lines) and not lines[-1]:
        lines.pop()
    return raw_lines, lines, sum(len(line) + 1 for line in raw_lines)


__all__ = [
    "CODE_THEMES",
    "DRACULA_THEME",
    "GITHUB_DARK_THEME",
    "MONOKAI_THEME",
    "ONEDARK_THEME",
    "resolve_token_color",
    "tokenize_source_code",
]
