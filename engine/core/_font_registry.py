"""Font family alias registry, disk font path resolution, and typeface caching."""

import os
import re
import sys
from typing import Any, Dict, Optional, Tuple
import skia

__all__ = [
    "RenderResult",
    "_FONT_CACHE",
    "_contains_devanagari",
    "get_typeface",
    "resolve_font_family_name",
]

_TYPEFACE_CACHE: Dict[Tuple[Optional[str], bool, bool], skia.Typeface] = {}
_FONT_CACHE: Dict[Tuple[Optional[str], int, bool, bool], Any] = {}
_WARNED_MISSING_FONTS: set = set()
_MAX_FONT_CACHE_SIZE = 256

_ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENGINE_FONT_DIR = os.path.join(_ENGINE_DIR, "fonts")
_ROOT_DIR = os.path.dirname(_ENGINE_DIR)
_ROOT_FONT_DIR = os.path.join(_ROOT_DIR, "fonts")
_FONT_DIRS = [_ENGINE_FONT_DIR, _ROOT_FONT_DIR]

_DEFAULT_FONT_BOLD = "Inter_24pt-Bold.ttf"
_DEFAULT_FONT_REGULAR = "Inter_24pt-Medium.ttf"

_FAMILY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "inter": {
        "family": "Inter", "regular": "Inter_24pt-Medium.ttf", "medium": "Inter_24pt-Medium.ttf",
        "semibold": "Inter_24pt-Bold.ttf", "bold": "Inter_24pt-Bold.ttf",
        "italic": "Inter_24pt-Italic.ttf", "bold_italic": "Inter_24pt-Bold.ttf",
    },
    "firacode": {
        "family": "Fira Code", "regular": "FiraCode-Regular.ttf", "medium": "FiraCode-Medium.ttf",
        "semibold": "FiraCode-Bold.ttf", "bold": "FiraCode-Bold.ttf",
    },
    "jetbrainsmono": {
        "family": "JetBrains Mono", "regular": "JetBrainsMono-Regular.ttf", "medium": "JetBrainsMono-Medium.ttf",
        "semibold": "JetBrainsMono-Bold.ttf", "bold": "JetBrainsMono-Bold.ttf",
    },
    "notosansdevanagari": {
        "family": "Noto Sans Devanagari", "regular": "NotoSansDevanagari-Regular.ttf",
        "medium": "NotoSansDevanagari-Medium.ttf", "semibold": "NotoSansDevanagari-SemiBold.ttf",
        "bold": "NotoSansDevanagari-Bold.ttf",
    },
    "oswald": {
        "family": "Oswald", "regular": "Oswald-Medium.ttf", "medium": "Oswald-Medium.ttf",
        "semibold": "Oswald-Bold.ttf", "bold": "Oswald-Bold.ttf",
    },
    "teko": {
        "family": "Teko", "regular": "Teko-Regular.ttf", "medium": "Teko-Medium.ttf",
        "semibold": "Teko-Bold.ttf", "bold": "Teko-Bold.ttf",
    },
    "khand": {
        "family": "Khand", "regular": "Khand-Regular.ttf", "medium": "Khand-Medium.ttf",
        "semibold": "Khand-SemiBold.ttf", "bold": "Khand-Bold.ttf",
    },
    "caveat": {
        "family": "Caveat", "regular": "Caveat-Medium.ttf", "medium": "Caveat-Medium.ttf",
        "semibold": "Caveat-Medium.ttf", "bold": "Caveat-Medium.ttf",
    },
    "kolkerbrush": {
        "family": "Kolker Brush", "regular": "KolkerBrush-Regular.ttf", "medium": "KolkerBrush-Regular.ttf",
        "semibold": "KolkerBrush-Regular.ttf", "bold": "KolkerBrush-Regular.ttf",
    },
    "sharetechmono": {
        "family": "Share Tech Mono", "regular": "ShareTechMono-Regular.ttf",
        "medium": "ShareTechMono-Regular.ttf", "semibold": "ShareTechMono-Regular.ttf",
        "bold": "ShareTechMono-Regular.ttf",
    },
}

_SEMANTIC_ALIASES: Dict[str, str] = {
    "sans": "inter", "sansserif": "inter", "sans-serif": "inter", "ui": "inter",
    "body": "inter", "default": "inter", "inter": "inter", "inter24pt": "inter",
    "code": "firacode", "fira": "firacode", "firacode": "firacode", "fira-code": "firacode",
    "mono": "jetbrainsmono", "monospace": "jetbrainsmono", "jetbrains": "jetbrainsmono",
    "jetbrainsmono": "jetbrainsmono", "jetbrains-mono": "jetbrainsmono",
    "hud": "sharetechmono", "tech": "sharetechmono", "terminal": "sharetechmono",
    "sharetech": "sharetechmono", "sharetechmono": "sharetechmono", "share-tech-mono": "sharetechmono",
    "title": "oswald", "heading": "oswald", "display": "oswald", "oswald": "oswald",
    "compact": "teko", "tall": "teko", "teko": "teko",
    "dynamic": "khand", "khand": "khand",
    "handwriting": "caveat", "chalk": "caveat", "script": "caveat", "caveat": "caveat",
    "brush": "kolkerbrush", "calligraphy": "kolkerbrush", "kolker": "kolkerbrush", "kolkerbrush": "kolkerbrush",
    "hindi": "notosansdevanagari", "devanagari": "notosansdevanagari", "marathi": "notosansdevanagari",
    "sanskrit": "notosansdevanagari", "nepali": "notosansdevanagari", "noto": "notosansdevanagari",
    "notosans": "notosansdevanagari", "notosansdevanagari": "notosansdevanagari",
}


def _get_default_font_path(bold: bool = False) -> Optional[str]:
    """Return absolute path to the bundled fallback font file."""
    fallback_file = _DEFAULT_FONT_BOLD if bold else _DEFAULT_FONT_REGULAR
    for f_dir in _FONT_DIRS:
        p = os.path.join(f_dir, fallback_file)
        if os.path.exists(p):
            return p
    return None


def _lookup_family_slug(font_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Resolve normalized family slug and optional variant suffix from ``font_name``."""
    norm = re.sub(r"[^a-z0-9]", "", font_name.lower())
    if norm.endswith("ttf") or norm.endswith("otf"):
        norm = norm[:-3]
    if norm in _SEMANTIC_ALIASES:
        return _SEMANTIC_ALIASES[norm], None
    for variant in ("bolditalic", "semibold", "bold", "italic", "medium", "regular"):
        if norm.endswith(variant) and len(norm) > len(variant):
            prefix = norm[:-len(variant)]
            if prefix in _SEMANTIC_ALIASES:
                return _SEMANTIC_ALIASES[prefix], variant
            if prefix in _FAMILY_REGISTRY:
                return prefix, variant
    if norm in _FAMILY_REGISTRY:
        return norm, None
    return None, None


def _pick_family_file(fam: Dict[str, Any], variant: Optional[str], bold: bool, italic: bool) -> Optional[str]:
    """Select the concrete font filename within ``fam`` for the requested weight/style."""
    if variant:
        if variant in fam:
            return fam[variant]
        if variant == "semibold":
            return fam.get("bold", fam.get("medium", fam["regular"]))
        if variant == "bolditalic":
            return fam.get("bold_italic", fam.get("bold", fam["regular"]))
    if bold and italic:
        return fam.get("bold_italic", fam.get("bold", fam["regular"]))
    if bold:
        return fam.get("bold", fam.get("semibold", fam.get("medium", fam["regular"])))
    if italic:
        return fam.get("italic", fam["regular"])
    return fam.get("regular", fam.get("medium", fam["bold"]))


def resolve_font_family_name(font_name: Optional[str]) -> str:
    """Resolve any font alias or filename into its canonical family display name."""
    if not font_name:
        return "Inter"
    fam_key, _ = _lookup_family_slug(str(font_name).strip())
    if fam_key and fam_key in _FAMILY_REGISTRY:
        return _FAMILY_REGISTRY[fam_key]["family"]
    return font_name


def _resolve_font_path(font_name: Optional[str], bold: bool = False, italic: bool = False) -> Optional[str]:
    """Resolve font filename, family name, or semantic alias to a concrete font file path."""
    if not font_name:
        return _get_default_font_path(bold=bold)
    raw_str = str(font_name).strip()
    if os.path.isabs(raw_str) and os.path.exists(raw_str):
        return raw_str
    for f_dir in _FONT_DIRS:
        direct = os.path.join(f_dir, raw_str)
        if os.path.exists(direct):
            return direct

    fam_key, variant = _lookup_family_slug(raw_str)
    if fam_key and fam_key in _FAMILY_REGISTRY:
        chosen = _pick_family_file(_FAMILY_REGISTRY[fam_key], variant, bold, italic)
        if chosen:
            for f_dir in _FONT_DIRS:
                p = os.path.join(f_dir, chosen)
                if os.path.exists(p):
                    return p

    fallback_file = _DEFAULT_FONT_BOLD if bold else _DEFAULT_FONT_REGULAR
    if raw_str not in _WARNED_MISSING_FONTS:
        _WARNED_MISSING_FONTS.add(raw_str)
        print(
            f"[ERROR] Font not found: '{raw_str}' does not exist in 'engine/fonts/'. "
            f"Falling back to default '{fallback_file}'.",
            file=sys.stderr,
        )
    return _get_default_font_path(bold=bold)


def get_typeface(font_name: Optional[str] = None, bold: bool = False, italic: bool = False) -> skia.Typeface:
    """Return cached ``skia.Typeface`` with bundled family resolution and clean fallback."""
    cache_key = (font_name, bool(bold), bool(italic))
    if cache_key in _TYPEFACE_CACHE:
        return _TYPEFACE_CACHE[cache_key]

    style = (
        skia.FontStyle.BoldItalic() if (bold and italic)
        else (skia.FontStyle.Bold() if bold else (skia.FontStyle.Italic() if italic else skia.FontStyle.Normal()))
    )
    resolved = _resolve_font_path(font_name, bold=bold, italic=italic)
    tf = skia.Typeface.MakeFromFile(resolved) if (resolved and os.path.exists(resolved)) else None
    if tf is None:
        default_path = _get_default_font_path(bold=bold)
        if default_path and os.path.exists(default_path):
            tf = skia.Typeface.MakeFromFile(default_path)
    if tf is None:
        try:
            tf = skia.FontMgr.RefDefault().matchFamilyStyle("sans-serif", style)
        except (RuntimeError, AttributeError, TypeError):
            tf = skia.Typeface.MakeFromName("sans-serif", style)
    if len(_TYPEFACE_CACHE) >= _MAX_FONT_CACHE_SIZE:
        _TYPEFACE_CACHE.pop(next(iter(_TYPEFACE_CACHE)))
    _TYPEFACE_CACHE[cache_key] = tf
    return tf


def _contains_devanagari(text: str) -> bool:
    """Return True when ``text`` contains Devanagari script code points."""
    return any(("\u0900" <= ch <= "\u097F") or ("\uA8E0" <= ch <= "\uA8FF") for ch in text)


class RenderResult(tuple):
    """Rendered ``(surface, rect)`` 2-tuple returned by ``SkiaFont.render()``."""

    def __new__(cls, surf: Any, rect: Any):
        """Construct a 2-tuple wrapping rendered ``surf`` and bounding ``rect``."""
        return super().__new__(cls, (surf, rect))

    @property
    def surface(self) -> Any:
        """Rendered ``Surface`` element."""
        return self[0]

    @property
    def rect(self) -> Any:
        """Bounding ``Rect`` of rendered text."""
        return self[1]

    def draw(self, *args, **kwargs) -> Any:
        """Forward draw call to the rendered surface."""
        return self[0].draw(*args, **kwargs)

    def fill(self, *args, **kwargs) -> Any:
        """Forward fill call to the rendered surface."""
        return self[0].fill(*args, **kwargs)

    def copy(self) -> Any:
        """Return a shallow copy of the rendered surface."""
        return self[0].copy()

    @property
    def image(self) -> Any:
        """Snapshot ``skia.Image`` of the rendered surface."""
        return self[0].image

    def to_image(self) -> Any:
        """Convert rendered surface to a ``skia.Image``."""
        return self[0].image
