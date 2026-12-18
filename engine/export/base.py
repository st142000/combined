"""
Unified GameScene Export Engine.

Provides an extensible Strategy/Registry pipeline for exporting GameScene
instances to video, still raster images, Animated GIFs, and interactive HTML5 player bundles.
"""

import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, Union

__all__ = ["BaseSceneExporter", "ExportRegistry", "ExportResult"]


@dataclass
class ExportResult:
    """
    Standardized result metadata returned by all scene exporters.
    Enables programmatic inspection, logging, testing, and UI telemetry.
    """
    path: str
    format: str
    file_size_kb: float = 0.0
    duration_sec: float = 0.0
    frame_count: int = 0
    resolution: Tuple[int, int] = (0, 0)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def exists(self) -> bool:
        """Return whether the exported artifact exists on disk."""
        return os.path.exists(self.path)

    def __str__(self) -> str:
        """Return a human-readable export summary line."""
        res_str = f"{self.resolution[0]}x{self.resolution[1]}" if self.resolution != (0, 0) else "Vector"
        dur_str = f", {self.duration_sec:.2f}s" if self.duration_sec > 0 else ""
        frames_str = f", {self.frame_count} frames" if self.frame_count > 0 else ""
        return (
            f"[+] {self.format.upper()} exported: {self.path} "
            f"({res_str}{dur_str}{frames_str}, {self.file_size_kb:.1f} KB)"
        )


class BaseSceneExporter(ABC):
    """
    Abstract contract for all scene export strategies.
    Concrete exporters implement this interface to serialize GameScene frames into
    video, vector graphics, animated raster, or document formats.
    """
    format_name: str = ""
    supported_extensions: Tuple[str, ...] = ()
    description: str = ""

    @abstractmethod
    def export(self, scene: Any, output_path: str, **kwargs) -> ExportResult:
        """
        Executes the export pipeline on the given GameScene instance.

        Args:
            scene: A GameScene instance (initialized or ready for setup).
            output_path: Target filesystem path for the output deliverable.
            **kwargs: Format-specific parameters (e.g. fps, loop, scale, optimize).

        Returns:
            ExportResult with validated file metadata and telemetry.
        """
        pass

    def _prepare_scene(self, scene: Any):
        """Standardizes scene initialization and layout resolution prior to rendering."""
        if isinstance(scene, type):
            return
        if not getattr(scene, "_is_setup", False):
            if hasattr(scene, "setup"):
                scene.setup()
            scene._is_setup = True

        if hasattr(scene, "layout") and not getattr(scene, "_layout_applied", False):
            try:
                scene.layout.apply()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                print(f"[!] Warning: Layout apply failed: {exc}")
            scene._layout_applied = True

    def _get_file_size_kb(self, path: Union[str, os.PathLike]) -> float:
        """Return exported file or directory bundle size in kibibytes, or 0.0 when missing."""
        p = os.fspath(path)
        if not os.path.exists(p):
            return 0.0
        if os.path.isdir(p):
            total_bytes = 0
            for root, _, files in os.walk(p):
                for fn in files:
                    fp = os.path.join(root, fn)
                    if os.path.isfile(fp):
                        total_bytes += os.path.getsize(fp)
            return total_bytes / 1024.0
        return os.path.getsize(p) / 1024.0


class ExportRegistry:
    """
    Thread-safe central registry managing all registered scene export strategies.
    Enables polymorphic dispatch via `ExportRegistry.export(scene, output_path)`.
    """
    _lock = threading.RLock()
    _exporters_by_ext: Dict[str, BaseSceneExporter] = {}
    _exporters_by_name: Dict[str, BaseSceneExporter] = {}

    @classmethod
    def register(cls, exporter_cls_or_instance: Union[Type[BaseSceneExporter], BaseSceneExporter]):
        """Registers a scene exporter class or instance."""
        instance = exporter_cls_or_instance() if isinstance(exporter_cls_or_instance, type) else exporter_cls_or_instance
        name = (getattr(instance, "format_name", "") or "").strip().lower()
        with cls._lock:
            if name:
                cls._exporters_by_name[name] = instance

            for alias in getattr(instance, "aliases", ()):
                clean_alias = str(alias).strip().lower()
                if clean_alias:
                    cls._exporters_by_name[clean_alias] = instance

            for ext in getattr(instance, "supported_extensions", ()):
                raw_ext = str(ext).strip().lower()
                if not raw_ext:
                    continue
                clean_ext = raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
                cls._exporters_by_ext[clean_ext] = instance

    @classmethod
    def get(cls, format_or_path: Union[str, os.PathLike]) -> Optional[BaseSceneExporter]:
        """
        Resolves an exporter strategy by explicit format name (e.g. 'gif', 'svg')
        or by file extension derived from a filename or Path (e.g. 'output.mp4').
        """
        query = str(os.fspath(format_or_path)).lower().strip()
        if not query:
            return None

        with cls._lock:
            if query in cls._exporters_by_name:
                return cls._exporters_by_name[query]

            _, ext = os.path.splitext(query)
            if ext and ext in cls._exporters_by_ext:
                return cls._exporters_by_ext[ext]

            dot_query = f".{query}" if not query.startswith(".") else query
            if dot_query in cls._exporters_by_ext:
                return cls._exporters_by_ext[dot_query]

        return None

    @classmethod
    def supported_formats(cls) -> List[str]:
        """Returns sorted list of registered format names."""
        with cls._lock:
            return sorted(list(cls._exporters_by_name.keys()))

    @classmethod
    def supported_extensions(cls) -> List[str]:
        """Returns sorted list of registered file extensions."""
        with cls._lock:
            return sorted(list(cls._exporters_by_ext.keys()))

    @classmethod
    def export(
        cls,
        scene: Any,
        output_path: Union[str, os.PathLike],
        format: Optional[str] = None,
        **kwargs
    ) -> ExportResult:
        """
        Unified multi-deliverable exporter dispatcher.
        Automatically resolves format from output_path or explicit format argument,
        validates output directory, and dispatches to the registered strategy.
        """
        out_str = os.fspath(output_path)
        if format is not None and str(format).strip():
            exporter = cls.get(str(format))
            if exporter is None:
                supported_fmts = ", ".join(cls.supported_formats())
                raise ValueError(
                    f"Unsupported explicit export format '{format}'. "
                    f"Supported formats: {supported_fmts}"
                )
        else:
            exporter = cls.get(out_str)
            if exporter is None:
                supported = ", ".join(cls.supported_extensions())
                raise ValueError(
                    f"Unsupported export deliverable for path '{out_str}'. "
                    f"Supported file extensions: {supported}"
                )

        parent_dir = os.path.dirname(os.path.abspath(out_str))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        return exporter.export(scene, out_str, **kwargs)

