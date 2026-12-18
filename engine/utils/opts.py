"""Shared keyword-option extraction and signature exposure helpers."""

import importlib
import inspect
from typing import Any, Callable, Dict, Iterable, Tuple, TypeVar

_T = TypeVar("_T")
_ADDON_CACHE: Dict[Tuple[str, str], Any] = {}

__all__ = [
    "expose_opts_signature",
    "extract_opts",
    "mirror_opts_signature",
    "resolve_addon",
    "resolve_named_preset",
    "split_opts",
]


def extract_opts(opts: Dict[str, Any], defaults: Dict[str, Any], fn_name: str) -> Dict[str, Any]:
    """Extract known keyword arguments with defaults and reject unknown keys."""
    unknown = set(opts) - set(defaults)
    if unknown:
        raise TypeError(
            f"{fn_name}() got unexpected keyword argument(s): {', '.join(sorted(unknown))}"
        )
    return {key: opts.get(key, default) for key, default in defaults.items()}


def split_opts(
    kwargs: Dict[str, Any],
    defaults: Dict[str, Any],
    passthrough_keys: Iterable[str] = (),
    reject_unknown: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Extract option keys in ``defaults`` without mutating ``kwargs``, forwarding ``passthrough_keys``."""
    remaining = dict(kwargs)
    extracted = {key: remaining.pop(key, default) for key, default in defaults.items()}
    if not reject_unknown:
        return extracted, remaining
    allowed = set(passthrough_keys)
    forwarded = {key: remaining.pop(key) for key in list(remaining) if key in allowed}
    if remaining:
        raise TypeError(
            f"Unexpected keyword argument(s): {', '.join(sorted(remaining))}"
        )
    return extracted, forwarded


def expose_opts_signature(fn: Callable[..., Any], defaults: Dict[str, Any]) -> None:
    """Update ``fn.__signature__`` to expose ``defaults`` as keyword-only parameters."""
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.kind != inspect.Parameter.VAR_KEYWORD]
    existing = {p.name for p in params}
    for key, val in defaults.items():
        if key not in existing:
            params.append(inspect.Parameter(key, inspect.Parameter.KEYWORD_ONLY, default=val))
    fn.__signature__ = sig.replace(parameters=params)


def mirror_opts_signature(
    fn: Callable[..., Any],
    source_fn: Callable[..., Any],
    exclude: Iterable[str] = (),
) -> None:
    """Mirror optional and keyword-only parameters from ``source_fn`` onto ``fn.__signature__``."""
    sig = inspect.signature(fn)
    src_sig = inspect.signature(source_fn)
    params = [
        p for p in sig.parameters.values()
        if p.kind != inspect.Parameter.VAR_KEYWORD
    ]
    existing = {p.name for p in params}
    excluded = set(exclude)
    for p in src_sig.parameters.values():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.name in existing or p.name in excluded:
            continue
        if p.kind == inspect.Parameter.KEYWORD_ONLY or p.default is not inspect.Parameter.empty:
            params.append(p.replace(kind=inspect.Parameter.KEYWORD_ONLY))
            existing.add(p.name)
    fn.__signature__ = sig.replace(parameters=params)


def resolve_named_preset(name: str, mapping: Dict[str, _T], kind: str = "preset") -> _T:
    """Case-insensitively resolves a named entry from ``mapping``, raising ValueError on unknown keys."""
    if not isinstance(name, str):
        raise TypeError(f"Expected str for {kind}, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown {kind}: {name!r}; expected one of: {', '.join(sorted(mapping))}")
    return mapping[key]


def resolve_addon(module_name: str, symbol: str) -> Any:
    """Resolve and cache ``symbol`` from ``module_name`` lazily on demand."""
    key = (module_name, symbol)
    if key not in _ADDON_CACHE:
        mod = importlib.import_module(module_name)
        _ADDON_CACHE[key] = getattr(mod, symbol)
    return _ADDON_CACHE[key]
