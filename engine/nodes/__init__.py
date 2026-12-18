"""
engine.nodes
~~~~~~~~~~~~
Scene Graph and Spatial Hierarchy Subsystem.

Provides the foundational Node hierarchy for all visual, geometric,
mathematical, character, physics, and asset entities rendered across
Google Skia and ModernGL pipelines.
"""

from .node import Node, NodeGroup, Animation
from ._reveal import _RevealMixin
from .image import ImageNode
from .svg import SVGNode, CheckMarkNode, CrossMarkNode

__all__ = [
    "Node",
    "NodeGroup",
    "Animation",
    "_RevealMixin",
    "ImageNode",
    "SVGNode",
    "CheckMarkNode",
    "CrossMarkNode",
]

