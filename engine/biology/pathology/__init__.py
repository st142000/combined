"""
Clinical Pathology & Disease Explainer Subsystem.
Canonical location: engine.biology.pathology

Provides hospital-grade pathology simulations and disease explainers:
  • Coronary Artery Disease (CAD) & Acute Myocardial Infarction (STEMI)
  • Atherosclerotic Plaque Rupture & Intraluminal Thrombosis
  • Pathological Lead II ST-Elevation ECG Synthesis
  • Percutaneous Coronary Intervention (PCI) Balloon Angioplasty & Stent Deployment
"""

from .coronary_artery_disease import (
    CAD_STAGES,
    draw_coronary_artery_cross_section,
    draw_pathological_ecg,
    draw_clinical_biomarkers_card,
)

__all__ = [
    "CAD_STAGES",
    "draw_coronary_artery_cross_section",
    "draw_pathological_ecg",
    "draw_clinical_biomarkers_card",
]
