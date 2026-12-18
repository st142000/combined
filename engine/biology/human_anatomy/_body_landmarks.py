"""Authoritative anatomical fiducial landmarks and deglutition trajectory builders."""

from typing import Any
import numpy as np
from scipy.interpolate import CubicSpline

__all__ = ["attach_deglutition_trajectory", "populate_atlas_landmarks"]

_LANDMARK_POINTS = {
    "mouth_landmark": [0.0, 114.8, 14.5],
    "oral_cavity_landmark": [0.0, 113.8, 10.5],
    "oropharynx_landmark": [0.0, 111.5, 6.2],
    "laryngopharynx_landmark": [0.0, 108.9, 4.4],
    "ues_landmark": [-0.04, 101.04, 0.68],
    "cervical_esophagus_landmark": [0.35, 88.5, -0.4],
    "thoracic_esophagus_landmark": [0.92, 72.24, 0.43],
    "les_landmark": [2.86, 54.27, 4.67],
    "stomach_cardia_landmark": [3.60, 54.00, 5.10],
    "stomach_fundus_landmark": [15.34, 56.03, 6.89],
    "stomach_body_landmark": [6.83, 49.73, 9.04],
    "stomach_antrum_landmark": [2.83, 41.59, 13.44],
    "stomach_pylorus_landmark": [1.80, 41.00, 14.20],
}


def _attach_part_landmarks(atlas: Any) -> None:
    """Binds permanent landmark coordinates onto mandible, hyoid, esophagus, and stomach parts."""
    if hasattr(atlas, "mandible"):
        m = atlas.mandible
        m.set_landmark("incisors", np.array([0.0, 114.04, 14.14], dtype=np.float32))
        m.set_landmark("mental_protuberance", np.array([0.0, 113.52, 15.70], dtype=np.float32))
        m.set_landmark("tmj_pivot", np.array([0.0, 122.50, 2.00], dtype=np.float32))
        m.incisors_landmark = m.landmarks["incisors"]
        m.tmj_pivot = m.landmarks["tmj_pivot"]
    if hasattr(atlas, "hyoid"):
        h = atlas.hyoid
        h.set_landmark("body", np.array([0.0, 110.10, 7.50], dtype=np.float32))
        h.body_landmark = h.landmarks["body"]
    if hasattr(atlas, "esophagus"):
        eso = atlas.esophagus
        eso.set_landmark("ues", atlas.ues_landmark)
        eso.set_landmark("cervical", atlas.cervical_esophagus_landmark)
        eso.set_landmark("thoracic", atlas.thoracic_esophagus_landmark)
        eso.set_landmark("les", atlas.les_landmark)
        eso.ues_landmark = atlas.ues_landmark
        eso.les_landmark = atlas.les_landmark
    if hasattr(atlas, "stomach"):
        stm = atlas.stomach
        stm.set_landmark("cardia", atlas.stomach_cardia_landmark)
        stm.set_landmark("fundus", atlas.stomach_fundus_landmark)
        stm.set_landmark("body", atlas.stomach_body_landmark)
        stm.set_landmark("antrum", atlas.stomach_antrum_landmark)
        stm.set_landmark("pylorus", atlas.stomach_pylorus_landmark)
        stm.cardia_landmark = atlas.stomach_cardia_landmark
        stm.fundus_landmark = atlas.stomach_fundus_landmark
        stm.body_landmark = atlas.stomach_body_landmark
        stm.antrum_landmark = atlas.stomach_antrum_landmark
        stm.pylorus_landmark = atlas.stomach_pylorus_landmark


def attach_deglutition_trajectory(atlas: Any) -> None:
    """Precomputes the C1-smooth cubic spline trajectory from oral aperture to stomach body."""
    atlas._traj_times = np.array(
        [0.000, 0.125, 0.250, 0.350, 0.450, 0.550, 0.650, 0.750, 0.800, 0.900, 1.000],
        dtype=np.float32,
    )
    atlas._traj_nodes = np.array([
        atlas.mouth_landmark,
        atlas.oral_cavity_landmark,
        atlas.oropharynx_landmark,
        atlas.laryngopharynx_landmark,
        atlas.ues_landmark,
        atlas.cervical_esophagus_landmark,
        atlas.thoracic_esophagus_landmark,
        np.array([1.80, 62.50, 2.50], dtype=np.float32),
        atlas.stomach_cardia_landmark,
        np.array([5.40, 51.80, 7.20], dtype=np.float32),
        atlas.stomach_body_landmark,
    ], dtype=np.float32)
    cs = CubicSpline(atlas._traj_times, atlas._traj_nodes)
    atlas._cs_traj = cs
    atlas._dense_traj_t = np.linspace(0.0, 1.0, 2000, dtype=np.float32)
    atlas._dense_traj_pos = cs(atlas._dense_traj_t).astype(np.float32)
    atlas._dense_traj_vel = cs(atlas._dense_traj_t, 1).astype(np.float32)


def populate_atlas_landmarks(atlas: Any) -> None:
    """Populates canonical fiducial attributes, alias lookup dictionary, and deglutition spline."""
    for attr, vec in _LANDMARK_POINTS.items():
        setattr(atlas, attr, np.array(vec, dtype=np.float32))
    atlas.landmarks = {
        "mouth": atlas.mouth_landmark, "oral_rima": atlas.mouth_landmark,
        "incisors": atlas.mouth_landmark, "lips": atlas.mouth_landmark,
        "oral_cavity": atlas.oral_cavity_landmark, "palate": atlas.oral_cavity_landmark,
        "tongue": atlas.oral_cavity_landmark, "oropharynx": atlas.oropharynx_landmark,
        "fauces": atlas.oropharynx_landmark, "pharynx": atlas.oropharynx_landmark,
        "laryngopharynx": atlas.laryngopharynx_landmark, "hyoid": atlas.laryngopharynx_landmark,
        "epiglottis": atlas.laryngopharynx_landmark, "ues": atlas.ues_landmark,
        "upper_esophageal_sphincter": atlas.ues_landmark, "esophagus_top": atlas.ues_landmark,
        "cervical_esophagus": atlas.cervical_esophagus_landmark,
        "thoracic_esophagus": atlas.thoracic_esophagus_landmark, "les": atlas.les_landmark,
        "lower_esophageal_sphincter": atlas.les_landmark, "esophagus_bottom": atlas.les_landmark,
        "cardia": atlas.stomach_cardia_landmark, "ge_junction": atlas.stomach_cardia_landmark,
        "fundus": atlas.stomach_fundus_landmark, "stomach": atlas.stomach_body_landmark,
        "stomach_body": atlas.stomach_body_landmark, "antrum": atlas.stomach_antrum_landmark,
        "pylorus": atlas.stomach_pylorus_landmark,
    }
    _attach_part_landmarks(atlas)
    attach_deglutition_trajectory(atlas)
