"""
Google Skia UI — CodeBlock: First-Class Animated Syntax-Highlighted Code Component.
"""

import math
from typing import List, Tuple, Optional, Union, Dict, Set, Any

from engine.core._rect_anchors import RECT_ANCHOR_ATTRS
from engine.core.rect import Rect
from engine.core.font import get_font, SkiaFont
from ._code_render import _CodeBlockRenderMixin
from engine.utils.opts import expose_opts_signature, extract_opts, resolve_named_preset
from ._code_themes import (
    CODE_THEMES,
    DRACULA_THEME,
    GITHUB_DARK_THEME,
    MONOKAI_THEME,
    ONEDARK_THEME,
    tokenize_source_code,
)

_CODE_BLOCK_OPT_DEFAULTS: Dict[str, Any] = {
    "font_name": "FiraCode-Medium.ttf",
    "line_numbers": True,
    "window_chrome": True,
    "height": None,
    "highlight_lines": None,
    "dim_unfocused": True,
    "dim_opacity": 0.28,
    "line_reveal": 1.0,
    "typewriter": 1.0,
    "show_cursor": True,
    "cursor_blink": True,
    "padding": (30.0, 24.0, 35.0, 26.0),
    "corner_radius": 18.0,
    "border_width": 1.5,
    "border_color": None,
    "glow": True,
    "glow_width": 18.0,
    "glow_alpha": 0.22,
    "min_width": 520.0,
}


class CodeBlock(_CodeBlockRenderMixin):
    """
    First-Class Syntax-Highlighted Animated Code Presentation Component.
    Fully integrated with the Custom Skia Engine layout and coordinate system.
    """

    def __init__(
        self,
        code: str,
        lang: str = "python",
        title: Optional[str] = None,
        font_size: int = 22,
        theme: Union[str, Dict[str, Any]] = "onedark",
        width: Optional[float] = None,
        pos: Tuple[float, float] = (100.0, 100.0),
        **opts,
    ):
        """Initialize instance state."""
        cfg = extract_opts(opts, _CODE_BLOCK_OPT_DEFAULTS, "CodeBlock")
        self.code = code
        self.lang = (lang or "python").lower()
        self.title = title or f"snippet.{self._get_default_extension(self.lang)}"
        self.font_size = max(12, int(font_size))
        self.theme = self._resolve_theme(theme)
        self.explicit_width = width
        self.pos = [float(pos[0]), float(pos[1])]

        highlight_lines = self._apply_style_opts(cfg)

        self.highlight_lines: Set[int] = set()
        self._highlight_range: Optional[Tuple[float, float]] = None
        if highlight_lines is not None:
            self.set_highlights(highlight_lines)

        self._font: Optional[SkiaFont] = None
        self._num_font: Optional[SkiaFont] = None
        self._header_font: Optional[SkiaFont] = None
        self._badge_font: Optional[SkiaFont] = None
        self._tokenized_lines: List[List[Tuple[Any, str]]] = []
        self._line_strings: List[str] = []
        self._total_chars: int = 0
        self._dirty = True
        self._content_w: float = 0.0
        self._content_h: float = 0.0
        self._header_h: float = 52.0 if self.window_chrome else 0.0
        self._gutter_w: float = 0.0
        self._line_height: float = float(int(self.font_size * 1.55))

        self._init_fonts()
        self._tokenize()

    expose_opts_signature(__init__, _CODE_BLOCK_OPT_DEFAULTS)

    def _apply_style_opts(self, cfg: Dict[str, Any]) -> Optional[Union[List[int], Set[int], int]]:
        """Applies validated optional animation, chrome, border, and glow settings."""
        self.font_name = str(cfg["font_name"])
        self.line_numbers = bool(cfg["line_numbers"])
        self.window_chrome = bool(cfg["window_chrome"])
        self.explicit_height = cfg["height"]
        self.dim_unfocused = bool(cfg["dim_unfocused"])
        self.dim_opacity = max(0.05, min(1.0, float(cfg["dim_opacity"])))
        self.line_reveal = float(cfg["line_reveal"])
        self.typewriter = float(cfg["typewriter"])
        self.show_cursor = bool(cfg["show_cursor"])
        self.cursor_blink = bool(cfg["cursor_blink"])
        self.padding = cfg["padding"]
        self.corner_radius = float(cfg["corner_radius"])
        self.border_width = float(cfg["border_width"])
        self.border_color = cfg["border_color"] or self.theme["border"]
        self.glow = bool(cfg["glow"])
        self.glow_width = float(cfg["glow_width"])
        self.glow_alpha = float(cfg["glow_alpha"])
        self.min_width = float(cfg["min_width"])
        return cfg["highlight_lines"]

    @staticmethod
    def _get_default_extension(lang: str) -> str:
        """Return default extension."""
        exts = {
            "python": "py", "py": "py", "rust": "rs", "rs": "rs",
            "javascript": "js", "js": "js", "node": "js", "typescript": "ts", "ts": "ts",
            "cpp": "cpp", "c++": "cpp", "c": "c", "go": "go", "golang": "go",
            "bash": "sh", "sh": "sh", "shell": "sh", "html": "html", "css": "css",
            "json": "json", "yaml": "yml", "toml": "toml", "sql": "sql",
            "java": "java", "kotlin": "kt", "swift": "swift", "glsl": "glsl",
        }
        return exts.get(lang.lower(), "txt")

    def _resolve_theme(self, theme_input: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Internal helper to resolve theme."""
        if isinstance(theme_input, dict):
            base = ONEDARK_THEME.copy()
            base.update(theme_input)
            return base
        return resolve_named_preset(theme_input, CODE_THEMES, "code theme")

    @staticmethod
    def _load_font_with_fallback(primary: str, size: int, fallback: Optional[SkiaFont]) -> SkiaFont:
        """Internal helper to load font with fallback."""
        try:
            return get_font(primary, size)
        except (OSError, RuntimeError, ValueError):
            if fallback is not None:
                return fallback
            return get_font("FiraCode-Medium.ttf", size)

    def _init_fonts(self) -> None:
        """Internal helper to init fonts."""
        self._font = self._load_font_with_fallback(self.font_name, self.font_size, None)
        self._num_font = self._load_font_with_fallback("FiraCode-Regular.ttf", max(11, int(self.font_size * 0.82)), self._font)
        self._header_font = self._load_font_with_fallback("Inter_24pt-Medium.ttf", 17, self._font)
        self._badge_font = self._load_font_with_fallback("FiraCode-Medium.ttf", 13, self._font)

    def _tokenize(self) -> None:
        """Tokenizes source code into per-line spans and recomputes layout."""
        self._line_strings, self._tokenized_lines, self._total_chars = tokenize_source_code(self.code, self.lang)
        self._dirty = True
        self._measure_layout()

    def _measure_layout(self) -> None:
        """Calculates logical dimensions and layout offsets."""
        total_lines = len(self._line_strings)
        self._line_height = float(int(self.font_size * 1.55))
        self._header_h = 52.0 if self.window_chrome else 0.0
        self._gutter_w = max(48.0, self._num_font.measure(str(total_lines))[0] + 44.0) if self.line_numbers else 0.0

        max_code_w = max((self._font.measure(l)[0] for l in self._line_strings), default=0.0)
        pad_l, pad_t, pad_r, pad_b = self.padding
        needed_w = self._gutter_w + pad_l + max_code_w + pad_r

        if self.window_chrome:
            title_w = self._header_font.measure(self.title)[0]
            badge_w = self._badge_font.measure(self.lang.upper())[0] + 32.0
            needed_w = max(needed_w, 90.0 + title_w + 30.0 + badge_w + 20.0)

        self._content_w = max(self.min_width, self.explicit_width or needed_w)
        self._content_h = self.explicit_height or (self._header_h + pad_t + total_lines * self._line_height + pad_b)
        self._dirty = False

    def set_code(self, code: str, lang: Optional[str] = None) -> None:
        """Updates source code and re-lexes."""
        self.code = code
        if lang:
            self.lang = lang.lower()
        self._tokenize()

    def set_theme(self, theme: Union[str, Dict[str, Any]]) -> None:
        """Switches active color palette."""
        self.theme = self._resolve_theme(theme)
        self.border_color = self.theme["border"]

    def set_highlights(self, lines: Union[int, List[int], Set[int]]) -> None:
        """Sets focused 1-based line numbers."""
        self._highlight_range = None
        self.highlight_lines = {lines} if isinstance(lines, int) else set(lines)

    def highlight(self, *lines: int) -> None:
        """Highlights one or multiple line numbers."""
        self.set_highlights(list(lines))

    def clear_highlights(self) -> None:
        """Clears all highlighted lines."""
        self.highlight_lines.clear()
        self._highlight_range = None

    def focus_line(self, line_num: int) -> None:
        """Highlights a single line."""
        self._highlight_range = None
        self.highlight_lines = {int(line_num)}

    def set_highlight_range(self, start_line: float, end_line: float) -> None:
        """Sets a continuous fractional 1-based highlight range for gliding transitions."""
        s, e = min(float(start_line), float(end_line)), max(float(start_line), float(end_line))
        self._highlight_range = (s, e)
        i_start = max(1, int(math.floor(s + 0.35)))
        i_end = max(i_start, int(math.ceil(e - 0.35)))
        self.highlight_lines = set(range(i_start, i_end + 1))

    def interpolate_highlights(self, from_lines: Union[int, List[int], Set[int]], to_lines: Union[int, List[int], Set[int]], progress: float) -> None:
        """Smoothly glides the highlight bar between two states using Hermite smoothstep."""
        p = max(0.0, min(1.0, float(progress)))
        t = p * p * (3.0 - 2.0 * p)
        from_set = {from_lines} if isinstance(from_lines, int) else set(from_lines)
        to_set = {to_lines} if isinstance(to_lines, int) else set(to_lines)

        if not from_set and not to_set:
            self.clear_highlights()
            return
        if not from_set or not to_set:
            self.set_highlights(to_set or from_set)
            return
        self.set_highlight_range(
            min(from_set) + (min(to_set) - min(from_set)) * t,
            max(from_set) + (max(to_set) - max(from_set)) * t,
        )

    def _get_highlight_blocks(self) -> List[Tuple[float, float]]:
        """Return highlight blocks."""
        if self._highlight_range is not None:
            s, e = self._highlight_range
            return [(min(s, e), max(s, e))]
        if not self.highlight_lines:
            return []
        sorted_lines = sorted(self.highlight_lines)
        blocks: List[Tuple[float, float]] = []
        start = end = sorted_lines[0]
        for line_num in sorted_lines[1:]:
            if line_num == end + 1:
                end = line_num
            else:
                blocks.append((float(start), float(end)))
                start = end = line_num
        blocks.append((float(start), float(end)))
        return blocks

    def set_reveal(self, progress: float) -> None:
        """Sets animated line reveal progress (0..1 or line count)."""
        self.line_reveal = float(progress)

    def set_typewriter(self, progress: float) -> None:
        """Sets character typewriter progress in `[0.0, 1.0]`."""
        self.typewriter = max(0.0, min(1.0, float(progress)))

    def sync_scanner_highlight(self, progress: float) -> "CodeBlock":
        """Glides the highlighted code line proportionally to scanner sweep ``progress``."""
        if self._dirty:
            self._measure_layout()
        n_lines = max(1, len(self._tokenized_lines))
        p = max(0.0, min(1.0, float(progress)))
        line_f = 1.0 + p * max(0, n_lines - 1)
        self.set_highlight_range(line_f, line_f)
        return self

    def get_size(self) -> Tuple[float, float]:
        """Returns logical `(width, height)`."""
        if self._dirty:
            self._measure_layout()
        return (self._content_w, self._content_h)

    @property
    def total_width(self) -> float:
        """Logical content width."""
        return self.get_size()[0]

    @property
    def total_height(self) -> float:
        """Logical content height."""
        return self.get_size()[1]

    @property
    def width(self) -> float:
        """Logical content width."""
        return self.get_size()[0]

    @property
    def height(self) -> float:
        """Logical content height."""
        return self.get_size()[1]

    def get_rect(self, **kwargs) -> Rect:
        """Returns `Rect` positioned via anchor keyword arguments and updates `self.pos`."""
        unknown = set(kwargs) - RECT_ANCHOR_ATTRS
        if unknown:
            raise TypeError(f"get_rect() got unexpected anchor keyword(s): {', '.join(sorted(unknown))}")
        w, h = self.get_size()
        r = Rect(int(self.pos[0]), int(self.pos[1]), int(w), int(h))
        for k, v in kwargs.items():
            setattr(r, k, v)
        self.pos[0], self.pos[1] = float(r.x), float(r.y)
        return r


__all__ = [
    "CodeBlock",
    "CODE_THEMES",
    "ONEDARK_THEME",
    "DRACULA_THEME",
    "GITHUB_DARK_THEME",
    "MONOKAI_THEME",
]
