"""
Engine Cartography Subsystem
Provides vector geopolitical mapping, projections, 3D rotating globe, choropleths, and animated transit routes.
"""

from ._data import CONTINENTS_GEO, HOTSPOT_REGIONS, get_all_countries, get_country_data
from ._projections import (
    calculate_geodesic_distance,
    is_point_visible_on_globe,
    lat_lon_to_xy,
    slerp_lat_lon,
    xy_to_lat_lon,
)
from ._render_globe import GLOBE_STYLES, draw_cartographic_globe
from ._render_overlays import (
    draw_cartographic_map,
    draw_choropleth,
    draw_country_highlight,
    draw_geo_route,
    draw_map_callout,
)

__all__ = [
    "lat_lon_to_xy",
    "xy_to_lat_lon",
    "is_point_visible_on_globe",
    "calculate_geodesic_distance",
    "slerp_lat_lon",
    "draw_cartographic_map",
    "draw_cartographic_globe",
    "draw_country_highlight",
    "draw_choropleth",
    "draw_geo_route",
    "draw_map_callout",
    "get_country_data",
    "get_all_countries",
    "CONTINENTS_GEO",
    "HOTSPOT_REGIONS",
    "GLOBE_STYLES",
]
