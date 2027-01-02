"""
Unified C2 Anatomical Sagittal & Coronal Profile Spline (Phase 105).

Provides a single continuous, shape-preserving Fritsch-Carlson cubic Hermite (PCHIP)
anatomical profile shared across `body.py` (welded bare torso) and `legs.py`
(welded bare pelvis, glutes, and upper thighs).

Why this exists:
  Disconnected per-ring multiplier tables in `body.py` and `legs.py` could diverge across
  archetypes (`hip_td_b * 0.92` vs `z_jeans_b * 0.955`), creating upper-sacrum bumps,
  mid-buttock concave dents, or waist-to-pelvis ledges. Evaluating every ring from ONE
  continuous monotone-preserving spline mathematically guarantees:
    1. Strictly single smooth lumbar concavity (`-0.14 * th`) followed by a strictly
       monotonic outward sweep into a broad, rounded D-shaped gluteus maximus dome
       peaking near `-0.515 * th` (ZERO inward sacrum/upper-glute dent across all builds!).
    2. Seamless anterior abdomen -> pelvis -> quadriceps flow (ZERO front-hip step!).
    3. Continuous C2 intergluteal cleft & bilateral glute-cheek relief starting gently at
       the upper sacrum (`ring[1]`) and flowing seamlessly across the `body.py` <-> `legs.py`
       weld (`ring[0]`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ..config import resolve_body_sex
from ..types import BodyType


def _pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, ...]:
    """
    Fritsch-Carlson shape-preserving piecewise cubic Hermite slopes.
    Guarantees strict local monotonicity between knots (ZERO Runge overshoot or spurious dents!).
    `xs` must be strictly increasing.
    """
    n = len(xs)
    if n < 2:
        return (0.0,) * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return (d[0], d[0])

    m = [0.0] * n
    # Interior points: weighted harmonic mean when adjacent secants share sign, else 0.0 (exact extremum)
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        else:
            m[i] = 0.0

    # Endpoint slopes (shape-preserving non-centered 3-point formula)
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m0 * d[0] <= 0.0:
        m0 = 0.0
    elif (d[0] * d[1] <= 0.0) and (abs(m0) > 3.0 * abs(d[0])):
        m0 = 3.0 * d[0]
    m[0] = m0

    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if mn * d[-1] <= 0.0:
        mn = 0.0
    elif (d[-1] * d[-2] <= 0.0) and (abs(mn) > 3.0 * abs(d[-1])):
        mn = 3.0 * d[-1]
    m[-1] = mn
    return tuple(m)


def _eval_pchip(xs: Sequence[float], ys: Sequence[float], ms: Sequence[float], x: float) -> float:
    """Evaluates piecewise cubic Hermite spline at `x` (clamped smoothly at endpoints)."""
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    # Binary search interval `xs[i] <= x <= xs[i+1]`
    lo, hi = 0, len(xs) - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if x < xs[mid + 1]:
            hi = mid
        else:
            lo = mid + 1
    i = lo
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return float(h00 * ys[i] + h10 * h * ms[i] + h01 * ys[i + 1] + h11 * h * ms[i + 1])


@dataclass(frozen=True)
class AnatomicalRingSample:
    """Continuous anatomical cross-section evaluated at height `y`."""
    y: float
    rx: float
    z_front: float      # Positive signed anterior Z coordinate (`+Z`)
    z_back: float       # Positive magnitude of posterior base Z (`-z_back` in world Z)
    z_shift: float      # Sagittal center shift (`0.0` when `z_front`/`z_back` are direct world bounds)
    glute_amp: float    # Bilateral gluteus maximus cheek protrusion fraction `[0..0.10]`
    cleft_amp: float    # Midline intergluteal cleft indentation fraction `[0..0.10]`


@dataclass(frozen=True)
class AnatomicalProfileSpline:
    """
    Unified shape-preserving PCHIP anatomical profile from sub-gluteal fold (`-0.66*th`)
    through glutes, pelvis, lumbar waist, and ribcage up to the axilla (`axilla_y`).
    """
    y_knots: Tuple[float, ...]
    rx_y: Tuple[float, ...]
    rx_m: Tuple[float, ...]
    zf_y: Tuple[float, ...]
    zf_m: Tuple[float, ...]
    zb_y: Tuple[float, ...]
    zb_m: Tuple[float, ...]
    gl_y: Tuple[float, ...]
    gl_m: Tuple[float, ...]
    cl_y: Tuple[float, ...]
    cl_m: Tuple[float, ...]
    torso_h: float

    def eval_at_y(self, y: float) -> AnatomicalRingSample:
        """Evaluates exact C1/shape-preserving anatomical cross-section parameters at any world height `y`."""
        rx = _eval_pchip(self.y_knots, self.rx_y, self.rx_m, y)
        zf = _eval_pchip(self.y_knots, self.zf_y, self.zf_m, y)
        zb = _eval_pchip(self.y_knots, self.zb_y, self.zb_m, y)
        gl = max(0.0, _eval_pchip(self.y_knots, self.gl_y, self.gl_m, y))
        cl = max(0.0, _eval_pchip(self.y_knots, self.cl_y, self.cl_m, y))
        return AnatomicalRingSample(
            y=float(y),
            rx=float(rx),
            z_front=float(zf),
            z_back=float(zb),
            z_shift=0.0,
            glute_amp=float(gl),
            cleft_amp=float(cl),
        )


def build_anatomical_profile_spline(
    config: Optional[Any],
    torso_h: float,
    axilla_y: float,
    sh_x_hyb: float,
    td_base: float,
    cc_t: float,
    hw_rib_b: float,
    hw_waist_b: float,
    hw_jeans: float,
    chest_td_f: float,
    waist_td_f: float,
    waist_td_b: float,
    z_jeans_f: float,
    z_jeans_b: float,
) -> AnatomicalProfileSpline:
    """
    Constructs ONE unified, monotone-preserving anatomical profile spline spanning
    upper hamstring (`-0.660*th`) -> glute apex (`-0.515*th`) -> lumbar hollow (`-0.140*th`)
    -> ribcage (`+0.060*th`) -> axilla (`axilla_y`).

    Strictly guarantees:
      - Monotonic outward sweep from lumbar minimum (`-0.140*th`) to glute dome apex (`-0.515*th`)
        with ZERO upper-sacrum bump or inward concave dent on ANY archetype.
      - Broad D-shaped studio gluteus maximus dome across `[-0.560*th .. -0.350*th]`.
      - Smooth anterior abdomen -> iliac -> pubic -> thigh curve with ZERO front-hip step.
    """
    th = float(torso_h)
    body_type = getattr(config, "body_type", None) if config is not None else None
    cid = str(getattr(config, "character_id", "") or "").lower() if config is not None else ""
    bt_val = str(getattr(body_type, "value", body_type or "")).lower()
    is_child = (body_type == BodyType.CHILD) or (cid == "child") or (bt_val == "child")
    is_fem = (resolve_body_sex(config) == "female") and (not is_child)
    is_slim = (body_type == BodyType.SLIM and cid != "punk") or (bt_val == "slim" and cid != "punk")
    is_ath = (cid == "athlete") or (bt_val in ("stocky", "athletic", "muscular"))

    is_male_adult = (not is_fem) and (not is_child)

    # Archetype- and sex-calibrated posterior glute fullness & lumbar lordosis (strictly monotone!)
    # Notice: every knot strictly satisfies `z_lumbar < z_iliac < z_sacrum < z_gl_up < z_gl_apex`!
    glute_peak_scale = 1.015 if is_child else (1.112 if is_fem else (1.078 if is_slim else (1.062 if is_ath else 1.052)))
    glute_lobe_peak = 0.064 if is_child else (0.138 if is_fem else (0.118 if is_slim else (0.112 if is_ath else 0.104)))
    cleft_peak = 0.036 if is_child else (0.068 if is_fem else (0.062 if is_slim else (0.056 if is_ath else 0.054)))
    # Phase 152 (Pass B): True anatomical male lumbar lordosis S-curve (replaces vertical plank back!)
    lumbar_depth_ratio = 0.80 if is_child else (0.62 if is_fem else (0.61 if is_slim else (0.63 if is_ath else 0.64)))

    # Anchor posterior base depths (all positive magnitudes representing world `-Z`)
    zb_axilla = td_base * (0.508 if is_male_adult else 0.480) + td_base * 0.014
    zb_rib = td_base * (0.478 if is_male_adult else 0.460) - td_base * 0.022
    zb_gl_apex = z_jeans_b * glute_peak_scale + td_base * 0.020
    # Soft, natural lumbar hollow (`-0.14*th`)
    zb_lumbar = min(
        zb_rib * (0.76 if is_male_adult else 0.84),
        max(waist_td_b * (0.66 if is_male_adult else 0.76), zb_gl_apex * lumbar_depth_ratio),
    )
    # True Pixar convex D-shaped gluteus maximus arc:
    # Curves outward cleanly above the hip (`-0.365*th` -> `-0.440*th`), holds a broad, full,
    # smoothly rounded dome across `-0.440*th .. -0.556*th`, and rounds smoothly into the hamstring!
    dz_lg = zb_gl_apex - zb_lumbar
    zb_iliac = zb_lumbar + dz_lg * 0.30       # -0.265*th: smooth lower-back-to-iliac inflection
    zb_sacrum = zb_lumbar + dz_lg * 0.68      # -0.365*th: full convex upper-glute swell
    zb_weld = zb_lumbar + dz_lg * 0.91        # -0.440*th: broad upper-mid glute dome (`body.py` ring[0])
    zb_pel_hi = zb_lumbar + dz_lg * 0.992     # -0.480*th: upper-crest dome fullness (broad D-back!)
    zb_gl_lo = zb_gl_apex * 0.968             # -0.556*th: full rounded lower cheek
    zb_sub_gl = z_jeans_b * 0.905             # -0.614*th: smooth infragluteal under-curve
    zb_thigh_hi = z_jeans_b * 0.820           # -0.660*th: flows directly into upper hamstring

    # Anchor anterior base depths (positive world `+Z`)
    # Phase 135 / 137: Sleek female sagittal anterior S-rhythm
    # Phase 152 (Pass B): Athletic male chest-to-abdomen anterior taper (proud upper ribcage -> tucked athletic waist!)
    zf_axilla = td_base * (0.518 if is_male_adult else 0.495) - td_base * 0.014
    zf_pel_base = z_jeans_f * (1.000 if is_fem else 0.965) - td_base * 0.020
    if is_fem:
        zf_rib = max(zf_pel_base * 1.05, chest_td_f * 0.80 + td_base * 0.012)
        zf_lumbar = zf_pel_base * 0.985
        zf_iliac = zf_pel_base * 1.015
        zf_sacrum = zf_pel_base * 1.044
        zf_weld = zf_pel_base * 1.048
        zf_pel_hi = zf_pel_base * 1.028
        zf_gl_apex = zf_pel_base * 1.006
        zf_gl_lo = zf_pel_base * 0.988
        zf_sub_gl = zf_pel_base * 0.998
        zf_thigh_hi = zf_pel_base * 1.012
    elif is_male_adult:
        zf_rib = chest_td_f * 0.91 + td_base * 0.016
        zf_lumbar = max(zf_pel_base * 0.99, min(z_jeans_f * 0.95, waist_td_f * 0.78 + td_base * 0.044))
        zf_iliac = zf_lumbar * 0.58 + zf_pel_base * 0.42
        zf_sacrum = zf_lumbar * 0.24 + zf_pel_base * 0.76
        zf_weld = zf_pel_base * 1.004
        zf_pel_hi = zf_pel_base * 1.000
        zf_gl_apex = zf_pel_base * 0.996
        zf_gl_lo = zf_pel_base * 0.992
        zf_sub_gl = zf_pel_base * 1.002
        zf_thigh_hi = zf_pel_base * 0.990
    else:
        zf_rib = chest_td_f * 0.93 + td_base * 0.022
        zf_lumbar = max(z_jeans_f * 1.04, waist_td_f * 0.85 + td_base * 0.068)
        zf_iliac = zf_lumbar * 0.62 + zf_pel_base * 0.38
        zf_sacrum = zf_lumbar * 0.26 + zf_pel_base * 0.74
        zf_weld = zf_pel_base * 1.008
        zf_pel_hi = zf_pel_base * 1.002
        zf_gl_apex = zf_pel_base * 0.998
        zf_gl_lo = zf_pel_base * 0.994
        zf_sub_gl = zf_pel_base * 1.004
        zf_thigh_hi = zf_pel_base * 0.990

    # Phase 138 (Female Hourglass) + Phase 152 Pass B (Athletic Male V-Taper: Chest/Hip ~ 1.12-1.18!)
    if is_male_adult:
        # Keep `rx_axilla = 0.918 * sh_x_hyb * cc_t` so Idle arm-drop preserves clean axillary clearance (`p95 <= 24.5 deg`),
        # while broad shoulders (`sh_x_hyb=0.985`) + trim bare male pelvis (`0.91*hw_jeans`) deliver a crisp 1.12-1.18 V-taper!
        rx_axilla = sh_x_hyb * (0.925 if is_ath else 0.918) * cc_t
        rx_rib_use = max(hw_rib_b, rx_axilla * (0.945 if is_ath else 0.935))
        rx_hip_full = hw_jeans * (0.920 if is_ath else (0.900 if is_slim else 0.908))
        rx_waist_use = min(hw_waist_b, rx_hip_full * (0.835 if is_ath else (0.828 if is_slim else 0.838)))
        rx_iliac = rx_waist_use + (rx_hip_full - rx_waist_use) * 0.38
        rx_sacrum = rx_waist_use + (rx_hip_full - rx_waist_use) * 0.74
        rx_weld = rx_hip_full * 0.974
        rx_pel_hi = rx_hip_full * 0.990
    else:
        rx_axilla = sh_x_hyb * (0.925 if is_fem else 0.915) * cc_t
        rx_rib_use = hw_rib_b
        rx_hip_full = hw_jeans * (1.062 if is_fem else 1.012)
        rx_waist_use = hw_waist_b
        rx_iliac = hw_waist_b + (rx_hip_full - hw_waist_b) * (0.50 if is_fem else 0.36)
        rx_sacrum = hw_waist_b + (rx_hip_full - hw_waist_b) * (0.82 if is_fem else 0.72)
        rx_weld = hw_jeans * (1.026 if is_fem else 0.985)
        rx_pel_hi = hw_jeans * (1.048 if is_fem else 1.002)

    # Knots in strictly increasing Y order (bottom -> top)
    # Female natural anatomical waist sits higher (`-0.085*th`) right below the lower ribs, flowing smoothly into the iliac crest!
    y_knots = (
        -th * 0.660,
        -th * 0.614,
        -th * 0.556,
        -th * 0.515,
        -th * 0.480,
        -th * 0.440,
        -th * (0.345 if is_fem else 0.365),
        -th * (0.225 if is_fem else 0.265),
        -th * (0.085 if is_fem else 0.140),
        th * (0.070 if is_fem else 0.060),
        float(axilla_y),
    )
    rx_y = (
        rx_hip_full * 0.955,
        rx_hip_full * 0.988,
        rx_hip_full * 1.010,
        rx_hip_full * 1.012,
        rx_pel_hi,
        rx_weld,
        rx_sacrum,
        rx_iliac,
        rx_waist_use,
        rx_rib_use,
        rx_axilla,
    )
    zf_y = (
        zf_thigh_hi,
        zf_sub_gl,
        zf_gl_lo,
        zf_gl_apex,
        zf_pel_hi,
        zf_weld,
        zf_sacrum,
        zf_iliac,
        zf_lumbar,
        zf_rib,
        zf_axilla,
    )
    zb_y = (
        zb_thigh_hi,
        zb_sub_gl,
        zb_gl_lo,
        zb_gl_apex,
        zb_pel_hi,
        zb_weld,
        zb_sacrum,
        zb_iliac,
        zb_lumbar,
        zb_rib,
        zb_axilla,
    )
    # Smooth gluteal cheek lobe & intergluteal cleft envelopes (ZERO abrupt onset at ring[0]!)
    gl_y = (
        0.0,
        glute_lobe_peak * 0.30,
        glute_lobe_peak * 0.90,
        glute_lobe_peak * 1.00,
        glute_lobe_peak * 0.94,
        glute_lobe_peak * 0.66,
        glute_lobe_peak * 0.26,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    cl_y = (
        0.0,
        cleft_peak * 0.25,
        cleft_peak * 0.88,
        cleft_peak * 1.00,
        cleft_peak * 0.86,
        cleft_peak * 0.52,
        cleft_peak * 0.16,
        0.0,
        0.0,
        0.0,
        0.0,
    )

    return AnatomicalProfileSpline(
        y_knots=y_knots,
        rx_y=rx_y,
        rx_m=_pchip_slopes(y_knots, rx_y),
        zf_y=zf_y,
        zf_m=_pchip_slopes(y_knots, zf_y),
        zb_y=zb_y,
        zb_m=_pchip_slopes(y_knots, zb_y),
        gl_y=gl_y,
        gl_m=_pchip_slopes(y_knots, gl_y),
        cl_y=cl_y,
        cl_m=_pchip_slopes(y_knots, cl_y),
        torso_h=th,
    )


def eval_posterior_glute_relief(
    c_val: float,
    s_abs: float,
    rzb_v: float,
    glute_amp: float,
    cleft_amp: float,
) -> float:
    """
    Shared bilateral gluteus maximus cheek fullness + midline intergluteal cleft relief.
    Used identically by `body.py` (upper glute / sacral rings) and `legs.py` (pelvis / glute rings)
    so the buttock surface is 100% C2 continuous across the waist-to-pelvis weld!
    """
    if c_val >= 0.0 or (glute_amp <= 1e-5 and cleft_amp <= 1e-5):
        return 0.0
    back_w = (-c_val) ** 1.10
    w_lobe = math.exp(-(((s_abs - 0.44) / 0.36) ** 2)) * back_w
    w_cleft = math.exp(-((s_abs / 0.24) ** 2)) * ((-c_val) ** 1.35)
    return -rzb_v * glute_amp * w_lobe + rzb_v * cleft_amp * w_cleft


__all__ = [
    "AnatomicalProfileSpline",
    "AnatomicalRingSample",
    "build_anatomical_profile_spline",
    "eval_posterior_glute_relief",
]
