"""
Clinical Anatomical Landmarks, 3D Leader Pins & Diagnostic Callout Badges.
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools

All coordinates follow the unified patient-space convention:
  +X = Patient Left, -X = Patient Right
  +Y = Superior,     -Y = Inferior
  +Z = Anterior,     -Z = Posterior
"""

from typing import Tuple, List, Dict, Any

import numpy as np

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale
from .calipers_3d import project_point_3d

__all__ = ["CLINICAL_LANDMARKS", "draw_clinical_landmarks"]


# ═══════════════════════════════════════════════════════════════════════
# CLINICAL 3D ANATOMICAL LANDMARKS DATABASE (Unified +X=L, +Y=S, +Z=A)
# ═══════════════════════════════════════════════════════════════════════

CLINICAL_LANDMARKS: Dict[str, List[Dict[str, Any]]] = {
    "heart": [
        {"name": "AORTIC ARCH", "desc": "Brachiocephalic, Carotid & Subclavian", "pos": (-3.0, 80.1, -5.6), "color": (255, 75, 75)},
        {"name": "LAD CORONARY ARTERY", "desc": "Anterior Interventricular (Widowmaker)", "pos": (17.0, 42.4, 21.1), "color": (255, 140, 40)},
        {"name": "RIGHT CORONARY ARTERY", "desc": "RCA Trunk & Acute Marginal Branches", "pos": (-11.9, 44.1, 15.4), "color": (255, 180, 50)},
        {"name": "PULMONARY TRUNK", "desc": "Right Ventricular Arterial Outflow", "pos": (2.8, 69.4, 13.0), "color": (60, 160, 255)},
        {"name": "CORONARY SINUS", "desc": "Myocardial Venous Confluence", "pos": (-3.9, 36.6, -4.8), "color": (50, 180, 255)},
        {"name": "MYOCARDIUM (LV)", "desc": "Thick High-Pressure Muscle Wall", "pos": (15.4, 35.3, 12.5), "color": (255, 100, 110)},
        {"name": "CARDIAC APEX", "desc": "Left Ventricular Apical Tip", "pos": (20.7, 29.9, 11.9), "color": (255, 200, 80)},
    ],
    "brain": [
        {"name": "PREFRONTAL CORTEX", "desc": "Executive Cognitive Architecture", "pos": (0.0, 26.0, 72.0), "color": (120, 220, 255)},
        {"name": "LATERAL VENTRICLE", "desc": "Cerebrospinal Fluid Core (CSF)", "pos": (16.9, 9.6, 1.0), "color": (40, 220, 255)},
        {"name": "CEREBELLAR FOLIA", "desc": "Motor Coordination & Proprioception", "pos": (-0.1, -36.8, -36.9), "color": (255, 140, 180)},
        {"name": "BRAINSTEM (PONS)", "desc": "Autonomic & Cranial Nerve Nuclei", "pos": (-0.2, -31.8, -1.3), "color": (255, 215, 80)},
        {"name": "THALAMUS", "desc": "Sensory Relay & Cortical Gating", "pos": (12.4, 6.1, -1.7), "color": (255, 190, 60)},
        {"name": "HIPPOCAMPUS", "desc": "Mesial Temporal Memory Circuit", "pos": (27.6, -10.0, 1.0), "color": (255, 140, 60)},
    ],
    "skull": [
        {"name": "FRONTAL BONE", "desc": "Supraorbital Margin & Coronal Suture", "pos": (0.2, 40.7, 37.5), "color": (240, 230, 210)},
        {"name": "ZYGOMATIC ARCH", "desc": "Malar Eminence & Infratemporal Fossa", "pos": (31.3, 3.9, 37.9), "color": (100, 220, 255)},
        {"name": "MANDIBLE", "desc": "Mental Protuberance & Alveolar Margin", "pos": (-0.1, -26.7, 30.1), "color": (255, 205, 100)},
        {"name": "TMJ CONDYLE", "desc": "Temporomandibular Articulation", "pos": (29.5, 0.0, 6.6), "color": (255, 130, 130)},
        {"name": "ATLAS (C1)", "desc": "Craniovertebral Condylar Support", "pos": (-0.1, -19.5, -12.2), "color": (255, 180, 120)},
        {"name": "AXIS (C2 DENS)", "desc": "Odontoid Rotational Pivot", "pos": (-0.2, -31.9, -12.3), "color": (255, 200, 140)},
        {"name": "C7 VERTEBRA", "desc": "Vertebra Prominens Junction", "pos": (0.3, -80.9, -14.4), "color": (240, 220, 160)},
    ],
    "lungs": [
        {"name": "TRACHEA", "desc": "Cartilaginous C-Ring Airway", "pos": (-2.5, 65.1, -1.8), "color": (100, 210, 255)},
        {"name": "CARINA BIFURCATION", "desc": "Tracheobronchial Splay Angle", "pos": (-1.7, 40.4, -6.7), "color": (60, 180, 255)},
        {"name": "R. LUNG UPPER LOBE", "desc": "Apical / Anterior Segment", "pos": (-24.9, 36.8, -4.1), "color": (140, 210, 255)},
        {"name": "L. CARDIAC NOTCH", "desc": "Pericardial Impression Cavity", "pos": (39.0, -0.5, 18.1), "color": (255, 100, 120)},
        {"name": "R. LOWER LOBE (BASE)", "desc": "Diaphragmatic Costophrenic Sulcus", "pos": (-30.3, 1.9, -20.2), "color": (120, 190, 240)},
        {"name": "L. LOWER LOBE", "desc": "Posterobasal Pulmonary Segment", "pos": (37.3, -3.4, -14.5), "color": (120, 190, 240)},
    ],
    "abdomen": [
        {"name": "LIVER (RIGHT LOBE)", "desc": "Largest Metabolic / Bile Organ", "pos": (-14.0, 14.0, 9.0), "color": (255, 110, 90)},
        {"name": "GALLBLADDER", "desc": "Biliary Concentration Reservoir", "pos": (-12.5, -1.7, 14.0), "color": (40, 220, 140)},
        {"name": "STOMACH (FUNDUS)", "desc": "Acid-Secreting Gastric Chamber", "pos": (14.0, 10.0, 10.0), "color": (255, 175, 130)},
        {"name": "SPLEEN", "desc": "Lymphoid Blood Filter", "pos": (25.9, 2.8, -4.5), "color": (220, 90, 150)},
        {"name": "PANCREAS", "desc": "Insulin & Exocrine Digestive Head", "pos": (1.8, -8.0, 4.8), "color": (255, 210, 90)},
        {"name": "TRANSVERSE COLON", "desc": "Haustral Intestinal Framework", "pos": (3.4, -22.0, 16.0), "color": (240, 180, 130)},
    ],
    "kidneys": [
        {"name": "RIGHT KIDNEY", "desc": "Renal Cortex & Glomerular Filter", "pos": (-32.8, 48.1, -0.4), "color": (255, 95, 105)},
        {"name": "LEFT KIDNEY", "desc": "Renal Medulla & Pelvis", "pos": (33.8, 57.6, -6.8), "color": (255, 95, 105)},
        {"name": "RIGHT URETER", "desc": "Retroperitoneal Urine Conduit", "pos": (-29.0, 19.2, -2.5), "color": (60, 220, 210)},
        {"name": "LEFT URETER", "desc": "Peristaltic Excretory Tube", "pos": (30.7, 30.6, -6.6), "color": (60, 220, 210)},
        {"name": "URINARY BLADDER", "desc": "Detrusor Smooth Muscle Reservoir", "pos": (0.7, -75.7, -6.3), "color": (255, 195, 110)},
    ],
    "skeleton": [
        {"name": "CRANIOFACIAL VAULT", "desc": "Skull, Mandible & Cervical C1-C7", "pos": (-0.1, 132.4, 9.7), "color": (245, 235, 215)},
        {"name": "THORACIC RIBCAGE", "desc": "12-Pair Ribs, Cartilages & Sternum", "pos": (0.0, 73.1, 17.9), "color": (230, 220, 200)},
        {"name": "VERTEBRAL COLUMN", "desc": "Continuous T1-L5 Spinal Architecture", "pos": (-0.1, 51.4, -7.3), "color": (240, 215, 170)},
        {"name": "PELVIC GIRDLE", "desc": "Sacrum & Bilateral Hip Bones", "pos": (0.0, 10.0, -10.6), "color": (235, 210, 160)},
        {"name": "HANDS & 10 FINGERS", "desc": "Carpals, Metacarpals & All Phalanges", "pos": (-46.6, -2.2, 5.1), "color": (255, 220, 180)},
        {"name": "LOWER EXTREMITIES", "desc": "Bilateral Femurs, Patellae & Tibiae", "pos": (-16.1, -38.3, -2.3), "color": (245, 230, 200)},
        {"name": "FEET & 10 TOES", "desc": "Calcaneus Heels, Metatarsals & All Toes", "pos": (-12.5, -147.8, -2.1), "color": (245, 235, 210)},
    ],
    "full_body": [
        {"name": "CRANIOFACIAL VAULT", "desc": "Cranium, Mandible & Brainstem", "pos": (-0.1, 132.4, 9.7), "color": (240, 230, 210)},
        {"name": "CARDIOVASCULAR CORE", "desc": "4-Chamber Heart & Aortic Arch", "pos": (1.2, 73.2, 4.8), "color": (255, 75, 85)},
        {"name": "PULMONARY LOBES", "desc": "Bilateral 5 Lobes & Trachea", "pos": (12.0, 79.6, 1.8), "color": (120, 210, 255)},
        {"name": "HEPATIC / VISCERA", "desc": "Liver, Gallbladder & Gastric Cavity", "pos": (-6.4, 53.7, 7.7), "color": (255, 130, 90)},
        {"name": "RENAL EXCRETORY", "desc": "Bilateral Kidneys, Ureters & Bladder", "pos": (-9.6, 36.0, 0.3), "color": (255, 100, 120)},
        {"name": "HANDS & 10 FINGERS", "desc": "Articulated Thumb, Index, Middle, Ring, Little", "pos": (-46.6, -2.2, 5.1), "color": (255, 220, 180)},
        {"name": "FEET & 10 TOES", "desc": "Articulated Heels, Metatarsals & All 10 Toes", "pos": (-12.5, -147.8, -2.1), "color": (245, 235, 210)},
    ],
}


def draw_clinical_landmarks(
    surface: Surface,
    landmarks: List[Dict[str, Any]],
    model_mat: np.ndarray,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    viewport_dim: float,
    center: Tuple[float, float],
    alpha: float = 1.0,
) -> None:
    """
    Renders diagnostic 3D leader pins & illuminated clinical callout badges.
    """
    if alpha <= 0.01:
        return

    cx, cy = center
    ui_sc = canvas_ui_scale(surface.canvas)
    badge_w = 215.0 * ui_sc
    badge_h = 38.0 * ui_sc
    min_gap = badge_h + 6.0 * ui_sc
    placed: List[Dict[str, Any]] = []
    for lm in landmarks:
        proj = project_point_3d(lm["pos"], model_mat, view_mat, proj_mat, viewport_dim, viewport_dim, center)
        if proj is None:
            continue
        sx, sy, sz = proj
        side = 1 if sx >= cx else -1
        dx = 88.0 * ui_sc * side
        dy = -36.0 * ui_sc if sy < cy else 36.0 * ui_sc
        placed.append({"lm": lm, "sx": sx, "sy": sy, "side": side, "tx": sx + dx, "ty": sy + dy, "dx": dx})

    for side_val in (-1, 1):
        grp = sorted((p for p in placed if p["side"] == side_val), key=lambda p: p["ty"])
        for i in range(1, len(grp)):
            if grp[i]["ty"] - grp[i - 1]["ty"] < min_gap:
                grp[i]["ty"] = grp[i - 1]["ty"] + min_gap

    line_sw = max(0.6, 1.0 * ui_sc)
    for item in placed:
        lm, sx, sy, tx, ty, dx = item["lm"], item["sx"], item["sy"], item["tx"], item["ty"], item["dx"]
        col = lm.get("color", (0, 229, 255))

        surface.draw_circle((sx, sy), 4.0 * ui_sc, fill=col, alpha=0.9 * alpha)
        surface.draw_circle((sx, sy), 8.0 * ui_sc, stroke=col, stroke_width=max(0.6, 1.2 * ui_sc), alpha=0.6 * alpha)

        surface.draw_line(col, (sx, sy), (sx + dx * 0.4, ty), width=line_sw, alpha=0.75 * alpha)
        surface.draw_line(col, (sx + dx * 0.4, ty), (tx, ty), width=line_sw, alpha=0.75 * alpha)

        bx = tx if dx > 0 else tx - badge_w
        by = ty - badge_h * 0.5

        surface.draw_rect(
            (bx, by, badge_w, badge_h),
            fill=(12, 16, 24),
            stroke=(45, 65, 95),
            stroke_width=line_sw,
            radius=5.0 * ui_sc,
            alpha=0.88 * alpha,
        )
        surface.draw_circle((bx + 12.0 * ui_sc, by + 12.0 * ui_sc), 3.0 * ui_sc, fill=col, alpha=alpha)
        surface.draw_text(lm["name"], (bx + 20.0 * ui_sc, by + 6.0 * ui_sc), size=max(6, int(round(10 * ui_sc))), bold=True, color=(240, 245, 255), alpha=alpha)
        surface.draw_text(lm["desc"], (bx + 20.0 * ui_sc, by + 20.0 * ui_sc), size=max(6, int(round(8.5 * ui_sc))), color=(140, 165, 195), alpha=0.85 * alpha)
