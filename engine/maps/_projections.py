"""Mathematical map projection, orthographic visibility, and geodesic SLERP utilities."""

import math
from typing import List, Optional, Tuple

__all__ = [
    "_project_orthographic_3d",
    "_clip_ring_orthographic_xy",
    "calculate_geodesic_distance",
    "is_point_visible_on_globe",
    "lat_lon_to_xy",
    "slerp_lat_lon",
    "xy_to_lat_lon",
]


def _wrap_lon(lon: float) -> float:
    """Wraps longitude in degrees into ``[-180, 180)``."""
    return ((float(lon) + 180.0) % 360.0) - 180.0


def _project_orthographic_3d(lat: float, lon: float, center_lat: float, center_lon: float) -> Tuple[float, float, float]:
    """Computes normalized 3D orthographic camera coordinates ``(x_cam, y_cam, z_cam)`` on unit sphere."""
    phi, lam = math.radians(float(lat)), math.radians(float(lon))
    phi0, lam0 = math.radians(float(center_lat)), math.radians(float(center_lon))
    d_lam = lam - lam0
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    cos_phi0, sin_phi0 = math.cos(phi0), math.sin(phi0)
    cos_dl = math.cos(d_lam)
    x_cam = cos_phi * math.sin(d_lam)
    y_cam = cos_phi0 * sin_phi - sin_phi0 * cos_phi * cos_dl
    z_cam = sin_phi0 * sin_phi + cos_phi0 * cos_phi * cos_dl
    return (x_cam, y_cam, z_cam)


def _append_limb_arc(
    out_pts: List[Tuple[float, float]],
    p_exit: Tuple[float, float],
    p_enter: Tuple[float, float],
    hidden_pts: List[Tuple[float, float]],
    cx: float,
    cy: float,
    radius: float,
) -> None:
    """Subdivides the horizon limb arc between an exit and re-entry point without chord cutting."""
    ang_e = math.atan2(p_exit[1], p_exit[0])
    ang_i = math.atan2(p_enter[1], p_enter[0])
    ccw = (ang_i - ang_e) % (2.0 * math.pi)
    cw = ccw - 2.0 * math.pi
    if hidden_pts:
        hx = sum(p[0] for p in hidden_pts) / len(hidden_pts)
        hy = sum(p[1] for p in hidden_pts) / len(hidden_pts)
        mid_ccw = ang_e + 0.5 * ccw
        mid_cw = ang_e + 0.5 * cw
        dot_ccw = math.cos(mid_ccw) * hx + math.sin(mid_ccw) * hy
        dot_cw = math.cos(mid_cw) * hx + math.sin(mid_cw) * hy
        delta = ccw if dot_ccw >= dot_cw else cw
    else:
        delta = cw if abs(cw) < abs(ccw) else ccw

    steps = max(1, int(abs(delta) / math.radians(5.0)))
    for k in range(1, steps):
        ang = ang_e + delta * (k / float(steps))
        out_pts.append((cx + radius * math.cos(ang), cy - radius * math.sin(ang)))


def _clip_ring_orthographic_xy(
    ring: List[Tuple[float, float]],
    center_lat: float,
    center_lon: float,
    zoom: float,
    width: float,
    height: float,
    globe_center: Optional[Tuple[float, float]] = None,
    globe_radius: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """
    Projects a geographic polygon ring onto an orthographic globe, clipping horizon-crossing
    edges onto the limb circle so backside vertices neither fold inward nor cut chords.
    """
    if len(ring) < 3:
        return []
    eff_w = max(1.0, float(width))
    eff_h = max(1.0, float(height))
    eff_zoom = max(1e-4, float(zoom))
    cx = float(globe_center[0]) if globe_center is not None else eff_w * 0.5
    cy = float(globe_center[1]) if globe_center is not None else eff_h * 0.5
    radius = float(globe_radius) if globe_radius is not None else min(eff_w, eff_h) * 0.40 * eff_zoom
    if radius <= 1e-6:
        return []

    cam_pts = [_project_orthographic_3d(lat, lon, center_lat, center_lon) for lat, lon in ring]
    if all(p[2] < 0.0 for p in cam_pts):
        return []
    if all(p[2] >= 0.0 for p in cam_pts):
        return [(cx + radius * x, cy - radius * y) for x, y, _ in cam_pts]

    def _cross_limb(p0: Tuple[float, float, float], p1: Tuple[float, float, float]) -> Tuple[float, float]:
        denom = p0[2] - p1[2]
        t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, p0[2] / denom))
        ix = p0[0] + t * (p1[0] - p0[0])
        iy = p0[1] + t * (p1[1] - p0[1])
        norm = math.hypot(ix, iy)
        return (ix / norm, iy / norm) if norm > 1e-9 else (1.0, 0.0)

    # Rotate list so iteration begins on a visible vertex if available (simplifies exit->hidden->enter spans)
    first_vis = next(i for i, p in enumerate(cam_pts) if p[2] >= 0.0)
    ordered = cam_pts[first_vis:] + cam_pts[:first_vis]

    out_xy: List[Tuple[float, float]] = []
    n = len(ordered)
    i = 0
    while i < n:
        x_i, y_i, z_i = ordered[i]
        if z_i >= 0.0:
            out_xy.append((cx + radius * x_i, cy - radius * y_i))
            i += 1
            continue
        # Transition from last visible ordered[i - 1] into hidden span
        p_prev = ordered[i - 1]
        p_exit = _cross_limb(p_prev, (x_i, y_i, z_i))
        out_xy.append((cx + radius * p_exit[0], cy - radius * p_exit[1]))
        hidden: List[Tuple[float, float]] = []
        while i < n and ordered[i][2] < 0.0:
            hidden.append((ordered[i][0], ordered[i][1]))
            i += 1
        p_next = ordered[i % n]
        p_enter = _cross_limb((ordered[i - 1][0], ordered[i - 1][1], ordered[i - 1][2]), p_next)
        _append_limb_arc(out_xy, p_exit, p_enter, hidden, cx, cy, radius)
        out_xy.append((cx + radius * p_enter[0], cy - radius * p_enter[1]))
    return out_xy


def lat_lon_to_xy(
    lat: float,
    lon: float,
    center_lat: float = 20.0,
    center_lon: float = 0.0,
    zoom: float = 1.0,
    width: float = 1920.0,
    height: float = 1080.0,
    projection: str = "mercator",
    globe_center: Optional[Tuple[float, float]] = None,
    globe_radius: Optional[float] = None,
) -> Tuple[float, float]:
    """Projects ``(lat, lon)`` degrees into 2D screen pixel coordinates."""
    proj_type = str(projection).lower()
    eff_zoom = max(1e-4, float(zoom))
    eff_w = max(1.0, float(width))
    eff_h = max(1.0, float(height))
    clamped_lat = max(-84.0, min(84.0, float(lat)))
    if proj_type in ("orthographic", "globe", "3d"):
        cx = float(globe_center[0]) if globe_center is not None else eff_w * 0.5
        cy = float(globe_center[1]) if globe_center is not None else eff_h * 0.5
        radius = float(globe_radius) if globe_radius is not None else min(eff_w, eff_h) * 0.40 * eff_zoom
        x_cam, y_cam, _ = _project_orthographic_3d(lat, lon, center_lat, center_lon)
        return (cx + radius * x_cam, cy - radius * y_cam)

    scale_base = (eff_w / 360.0) * eff_zoom
    d_lon = _wrap_lon(float(lon) - float(center_lon))
    x = (eff_w * 0.5) + (d_lon * scale_base)
    if proj_type == "mercator":
        lat_rad = math.radians(clamped_lat)
        c_lat_rad = math.radians(max(-84.0, min(84.0, float(center_lat))))
        y_proj = math.log(math.tan(math.pi * 0.25 + lat_rad * 0.5))
        c_proj = math.log(math.tan(math.pi * 0.25 + c_lat_rad * 0.5))
        y = (eff_h * 0.5) - ((y_proj - c_proj) * (eff_w / (2.0 * math.pi)) * eff_zoom)
    else:
        y = (eff_h * 0.5) - ((clamped_lat - float(center_lat)) * scale_base)
    return (x, y)


def _inverse_orthographic(
    x: float,
    y: float,
    center_lat: float,
    center_lon: float,
    zoom: float,
    width: float,
    height: float,
    globe_center: Optional[Tuple[float, float]],
    globe_radius: Optional[float],
) -> Optional[Tuple[float, float]]:
    """Inverse spherical orthographic projection returning None outside the globe disc."""
    eff_zoom = max(1e-4, float(zoom))
    eff_w = max(1.0, float(width))
    eff_h = max(1.0, float(height))
    cx = float(globe_center[0]) if globe_center is not None else eff_w * 0.5
    cy = float(globe_center[1]) if globe_center is not None else eff_h * 0.5
    radius = float(globe_radius) if globe_radius is not None else min(eff_w, eff_h) * 0.40 * eff_zoom
    if radius <= 1e-6:
        return None
    dx, dy = float(x) - cx, -(float(y) - cy)
    rho = math.hypot(dx, dy)
    if rho > radius:
        return None
    if rho < 1e-6:
        return (float(center_lat), float(center_lon))

    c = math.asin(min(1.0, rho / radius))
    phi0, lam0 = math.radians(float(center_lat)), math.radians(float(center_lon))
    sin_phi = max(-1.0, min(1.0, math.cos(c) * math.sin(phi0) + (dy * math.sin(c) * math.cos(phi0) / rho)))
    denom = rho * math.cos(phi0) * math.cos(c) - dy * math.sin(phi0) * math.sin(c)
    lam_rad = lam0 + math.atan2(dx * math.sin(c), denom)
    return (math.degrees(math.asin(sin_phi)), _wrap_lon(math.degrees(lam_rad)))


def xy_to_lat_lon(
    x: float,
    y: float,
    center_lat: float = 20.0,
    center_lon: float = 0.0,
    zoom: float = 1.0,
    width: float = 1920.0,
    height: float = 1080.0,
    projection: str = "mercator",
    globe_center: Optional[Tuple[float, float]] = None,
    globe_radius: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Inverse map projection converting screen ``(x, y)`` back to ``(lat, lon)``."""
    proj_type = str(projection).lower()
    eff_zoom = max(1e-4, float(zoom))
    eff_w = max(1.0, float(width))
    eff_h = max(1.0, float(height))
    if proj_type in ("orthographic", "globe", "3d"):
        return _inverse_orthographic(x, y, center_lat, center_lon, eff_zoom, eff_w, eff_h, globe_center, globe_radius)

    scale_base = (eff_w / 360.0) * eff_zoom
    lon = _wrap_lon(float(center_lon) + (float(x) - (eff_w * 0.5)) / scale_base)
    if proj_type == "mercator":
        y_diff = ((eff_h * 0.5) - float(y)) / ((eff_w / (2.0 * math.pi)) * eff_zoom)
        c_proj = math.log(math.tan(math.pi * 0.25 + math.radians(max(-84.0, min(84.0, float(center_lat)))) * 0.5))
        lat = max(-84.0, min(84.0, math.degrees(2.0 * math.atan(math.exp(y_diff + c_proj)) - math.pi * 0.5)))
    else:
        lat = max(-90.0, min(90.0, float(center_lat) + ((eff_h * 0.5) - float(y)) / scale_base))
    return (lat, lon)


def is_point_visible_on_globe(lat: float, lon: float, center_lat: float, center_lon: float, margin: float = 0.0) -> bool:
    """Checks whether ``(lat, lon)`` lies on the visible front hemisphere of a 3D globe."""
    _, _, z_cam = _project_orthographic_3d(lat, lon, center_lat, center_lon)
    return z_cam >= -float(margin)


def calculate_geodesic_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers using the Haversine formula."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return float(6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))


def slerp_lat_lon(lat1: float, lon1: float, lat2: float, lon2: float, fraction: float) -> Tuple[float, float]:
    """Spherical Linear Interpolation (SLERP) along the great-circle arc between two points."""
    f = max(0.0, min(1.0, float(fraction)))
    p1, l1 = math.radians(lat1), math.radians(lon1)
    p2, l2 = math.radians(lat2), math.radians(lon2)
    v1 = (math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1))
    v2 = (math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2))
    omega = math.acos(max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2])))
    if omega < 1e-5:
        return (float(lat1), float(lon1))
    sin_o = math.sin(omega)
    if abs(sin_o) < 1e-6:
        # Antipodal points: pick an orthogonal great-circle axis around v1
        ax = (1.0, 0.0, 0.0) if abs(v1[0]) < 0.9 else (0.0, 1.0, 0.0)
        ux = v1[1] * ax[2] - v1[2] * ax[1]
        uy = v1[2] * ax[0] - v1[0] * ax[2]
        uz = v1[0] * ax[1] - v1[1] * ax[0]
        ulen = math.hypot(ux, math.hypot(uy, uz))
        ux, uy, uz = ux / ulen, uy / ulen, uz / ulen
        theta = f * omega
        c, s = math.cos(theta), math.sin(theta)
        x = c * v1[0] + s * ux
        y = c * v1[1] + s * uy
        z = c * v1[2] + s * uz
        return (math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x)))
    a, b = math.sin((1.0 - f) * omega) / sin_o, math.sin(f * omega) / sin_o
    x, y, z = a * v1[0] + b * v2[0], a * v1[1] + b * v2[1], a * v1[2] + b * v2[2]
    return (math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x)))
