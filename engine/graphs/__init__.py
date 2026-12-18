"""
Mathematical Graphs & Data Visualization Package.

High-performance resolution-independent coordinate systems, function plotting,
discrete & statistical charts, calculus ribbons, network trees, and tabular grids.
All rendering is powered natively by Google Skia 2D vector synthesis.
"""

from .palettes import (
    GradientPalette,
    gradient_color,
    gradient_multicolor,
)
from .axes import Axes
from .overlays import (
    Tangent,
    Secant,
    ProjectionLines,
    IntersectionMarker,
)
from .functions import LineGraph, GraphExtremum
from .bar_chart import BarChart
from .histogram import Histogram
from .scatter_plot import ScatterPlot
from .pie_chart import PieChart
from .riemann import RiemannArea
from .locus import Locus
from .polar import PolarGraph
from .networks import NetworkTree
from .table import Table
from .heatmap import Heatmap

__all__ = [
    # Palettes & Color Tools
    "GradientPalette",
    "gradient_color",
    "gradient_multicolor",
    # Coordinate Systems
    "Axes",
    # Function Plotting & Continuous Curves
    "LineGraph",
    "GraphExtremum",
    "Tangent",
    "Secant",
    "ProjectionLines",
    "IntersectionMarker",
    # Discrete & Statistical Charts
    "BarChart",
    "Histogram",
    "ScatterPlot",
    "PieChart",
    # Calculus & Mathematical Analysis
    "RiemannArea",
    "Locus",
    # Polar Systems
    "PolarGraph",
    # Network Graphs & Trees
    "NetworkTree",
    # Tabular Data & Grids
    "Table",
    "Heatmap",
]
