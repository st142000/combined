"""
Clinical Anatomy Mesh Loader Subsystem
Canonical location: engine.biology.human_anatomy.loader

Provides high-performance loading and GPU caching of real clinical patient CT/MRI
segmented 3D meshes (BodyParts3D, Database Center for Life Science [DBCLS] / NBDC Release 4.0, CC BY 4.0).
Zero external dependencies: loads directly from compressed .npz clinical asset packages
with instantaneous (<3ms) loading into ModernGL GL3DMesh hardware buffers.
"""

from collections import OrderedDict
import os
from typing import Optional, Dict, Any, List, Tuple, Callable
import numpy as np

from engine.geometry.three_d import GL3DMesh, GL3DMaterial

__all__ = [
    "clear_clinical_asset_cache",
    "get_anatomy_attribution",
    "get_available_clinical_organs",
    "get_organ_metadata",
    "load_clinical_asset",
    "resolve_organ_key",
]

_DEFAULT_ATTRIBUTION = (
    "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"
)


def resolve_organ_key(organ: str) -> str:
    """Normalizes organ aliases and names to their canonical registry key."""
    raw = str(organ or "").strip().lower()
    return _ORGAN_ALIASES.get(raw, raw)


def get_anatomy_attribution(organ: Optional[str] = None) -> str:
    """Returns canonical CC BY 4.0 attribution independent of cache state (``""`` if CC0 / public domain)."""
    raw_attr = _DEFAULT_ATTRIBUTION
    if organ:
        key = resolve_organ_key(organ)
        cached = _LOADED_CACHE.get(key)
        if cached is not None and "attribution" in cached:
            raw_attr = str(cached["attribution"])
        else:
            meta = _ORGAN_METADATA.get(key)
            if meta and meta.get("source"):
                raw_attr = str(meta["source"])
    from .tools.attribution import format_anatomy_attribution
    return format_anatomy_attribution(raw_attr, compact=False)

_ORGAN_ALIASES: Dict[str, str] = {
    "cranium": "skull", "head": "skull",
    "digestive": "abdomen", "viscera": "abdomen", "gi": "abdomen",
    "urinary": "kidneys", "renal": "kidneys", "kidney": "kidneys",
    "lung": "lungs", "respiratory": "lungs", "pulmonary": "lungs",
    "ovary": "uterus", "ovaries": "uterus", "fallopian": "uterus", "fallopian_tube": "uterus",
    "mammary": "breast", "mammary_gland": "breast",
    "prostate": "male_reproductive", "seminal_vesicle": "male_reproductive",
    "ocular": "eye", "eyeball": "eye", "retina": "eye",
    "intervertebral_disks": "spinal_cord",
    "knee_joint": "knee",
    "mouth": "mouth_larynx", "larynx": "mouth_larynx",
    "skin": "skin_layers", "integument": "skin_layers",
    "vasculature": "vasculature_hra", "blood_vasculature": "vasculature_hra",
    "renal_corpuscle": "glomerulus", "podocytes": "glomerulus",
}

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
_LOADED_CACHE_MAX = 16
_LOADED_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def clear_clinical_asset_cache() -> None:
    """Clears the in-memory clinical anatomy mesh cache."""
    _LOADED_CACHE.clear()

_ORGAN_METADATA: Dict[str, Dict[str, Any]] = {
    "heart": {
        "title": "Human Heart, Coronary Arteries & Great Vessels",
        "modality": "High-Resolution 3.0T Cardiac MRI & Multislice Coronary CT Angiography (CCTA)",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Myocardium (Wall of Heart, 4 Chambers)",
            "Ascending Aorta & Aortic Arch with 3 Supra-Aortic Branches",
            "Descending Thoracic Aorta",
            "Pulmonary Arterial Trunk & Bifurcation",
            "Superior Vena Cava (SVC) & Inferior Vena Cava (IVC)",
            "Left Main Coronary Artery (LMCA)",
            "Left Anterior Descending Artery (LAD / Anterior Interventricular)",
            "Left Circumflex Artery (LCx)",
            "Right Coronary Artery (RCA Trunk & Acute Marginal Branches)",
            "Posterior Interventricular Artery (PDA)",
            "Great Cardiac Vein & Coronary Sinus",
            "Tricuspid & Mitral (Bicuspid) Atrioventricular Valves",
            "Papillary Muscles & Chordae Tendineae Anchors"
        ],
        "default_material": "living_myocardium",
    },
    "brain": {
        "title": "Human Brain, Ventricular System & Deep Nuclei",
        "modality": "High-Resolution 3.0T T1-Weighted Anatomical & CISS/FIESTA CSF MRI",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Cerebral Hemispheres (Gyri, Sulcal Convolutions & Sylvian Fissure)",
            "Cerebellum (Horizontal Folia & Hemispheres)",
            "Pons & Medulla Oblongata (Brainstem)",
            "Bilateral Lateral Ventricles (Frontal, Temporal & Occipital Horns)",
            "Third Ventricle & Cerebral Aqueduct of Sylvius",
            "Fourth Ventricle & Foramen of Luschka/Magendie Pathways",
            "Choroid Plexus (Cerebrospinal Fluid Filtration Glomus)",
            "Bilateral Thalami (Sensory Relay Complex)",
            "Bilateral Hippocampi (Limbic Memory Circuit)"
        ],
        "default_material": "cerebral_cortex",
    },
    "skull": {
        "title": "Human Skull, Craniofacial Skeletons & Cervical Spine (C1-C7)",
        "modality": "High-Resolution 64-Slice Helical Bone CT",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Frontal Bone & Supraorbital Margins",
            "Bilateral Parietal Bones & Sagittal Suture",
            "Occipital Bone, Condyles & Foramen Magnum",
            "Bilateral Temporal Bones, Styloid & Zygomatic Processes",
            "Sphenoid Bone (Greater Wings & Sella Turcica)",
            "Bilateral Zygomatic (Malar) Bones & Arches",
            "Bilateral Maxillae (Upper Jaw & Alveolar Arches)",
            "Nasal Bones & Piriform Aperture",
            "Mandible (Mental Protuberance, TMJ Condyles & Coronoid)",
            "Atlas (C1 Vertebra - Cranial Ring)",
            "Axis (C2 Vertebra - Odontoid Dens Pivot)",
            "C3-C6 Cervical Vertebral Column",
            "C7 Vertebra Prominens",
            "Hyoid Bone & Thyroid Cartilage Larynx Framework"
        ],
        "default_material": "cortical_bone",
    },
    "lungs": {
        "title": "Human Respiratory System (Lungs, Trachea & Bronchial Tree)",
        "modality": "High-Resolution 64-Slice Thoracic Chest CT",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Right Lung Upper Lobe (Superior)",
            "Right Lung Middle Lobe",
            "Right Lung Lower Lobe (Inferior / Basilar)",
            "Left Lung Upper Lobe (Cardiac Notch & Lingula)",
            "Left Lung Lower Lobe",
            "Trachea (Cartilaginous C-Rings)",
            "Bronchial Tree & Mainstem Bifurcation (Carina)"
        ],
        "default_material": "living_lung",
    },
    "abdomen": {
        "title": "Human Abdominal Viscera & Gastrointestinal Tract",
        "modality": "Contrast-Enhanced Multiphase Abdominal CT & MRCP",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Liver (Right and Left Hepatic Lobes)",
            "Gallbladder & Cystic Duct Biliary Reservoir",
            "Stomach (Fundus, Greater/Lesser Curvature & Pyloric Antrum)",
            "Spleen (Lymphoid Filtration Pulp)",
            "Pancreas (Head, Body & Tail Endocrine Gland)",
            "Duodenum (C-Loop Cross-Section)",
            "Colon (Large Intestine Ascending/Transverse/Descending)",
            "Rectum & Anal Canal",
            "Esophagus (Thoracic Segment)"
        ],
        "default_material": "visceral_organ",
    },
    "kidneys": {
        "title": "Human Renal & Urinary Excretory System",
        "modality": "Contrast CT Urography (CTU) & 3.0T Renal MRI",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Right Kidney (Renal Cortex, Medulla & Hilum)",
            "Left Kidney",
            "Right Retroperitoneal Ureter",
            "Left Retroperitoneal Ureter",
            "Urinary Bladder (Detrusor Reservoir)"
        ],
        "default_material": "renal_parenchyma",
    },
    "skeleton": {
        "title": "Complete Human Skeletal Framework (193 Segmented Bones, Fingers & Toes)",
        "modality": "Whole-Body Helical Bone CT Reconstruction",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Complete Cranium & Mandible (Frontal, Parietal, Temporal, Maxillae, Zygomatics, Nasal)",
            "Cervical Vertebral Column (C1 Atlas - C7 Prominens) & Hyoid Bone",
            "Bilateral Clavicles & Scapulae (Shoulder Girdle)",
            "Complete 12-Pair Thoracic Rib Cage & Costal Cartilages",
            "Sternum (Body & Manubrium)",
            "Thoracic & Lumbar Vertebral Column (T1-L5 Continuous Spine)",
            "Pelvic Girdle (Sacrum, Bilateral Hip Bones / Ilium, Ischium, Pubis)",
            "Upper Extremities (Bilateral Humerus, Radius & Ulna)",
            "Articulated Hands & Fingers (Bilateral Carpals, Metacarpals & All 10 Finger Phalanges)",
            "Lower Extremities (Bilateral Femurs, Patellae, Tibiae & Fibulae)",
            "Articulated Feet & Toes (Bilateral Calcaneus Heels, Talus Ankles, Metatarsals & All 10 Toe Phalanges)"
        ],
        "default_material": "cortical_bone",
    },
    "full_body": {
        "title": "Integrated Complete Human Anatomy 3D Atlas (220 Structures, Fingers & Toes)",
        "modality": "Multi-Modal Whole-Body CT/MRI High-Resolution Patient Fusion",
        "source": "BodyParts3D / DBCLS (NBDC Release 4.0, CC BY 4.0)",
        "structures": [
            "Complete 193-Bone Skeletal Armature with Fully Articulated Fingers & Toes",
            "Neurocranium with Cerebral Cortex & Cerebellum",
            "Cardiovascular Core (4-Chamber Myocardium, Ascending/Arch/Descending Aorta)",
            "Respiratory Lungs (Bilateral 5 Lobes, Trachea C-Rings & Carina)",
            "Abdominal Viscera (Liver, Gallbladder, Stomach, Spleen, Pancreas, Colon)",
            "Renal & Excretory System (Bilateral Kidneys, Ureters & Bladder)",
            "Connected Upper & Lower Extremities with Hand Fingers and Foot Toes"
        ],
        "default_material": "realistic",
    },
    "uterus": {
        "title": "Human Uterus, Ovaries & Fallopian Tubes (Female Reproductive Tract)",
        "modality": "Visible Human Female Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Uterus Body & Fundus", "Cervix & Canal", "Bilateral Ovaries", "Bilateral Fallopian Tubes"],
        "default_material": "soft_tissue",
    },
    "placenta": {
        "title": "Human Full-Term Placenta & Umbilical Vasculature",
        "modality": "Visible Human Female Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Placental Disc", "Chorionic & Basal Plates", "Umbilical Cord Vessels"],
        "default_material": "soft_tissue",
    },
    "breast": {
        "title": "Human Mammary Glands & Ductal Lobules",
        "modality": "Visible Human Female Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Bilateral Mammary Glands", "Lactiferous Ducts & Areola"],
        "default_material": "soft_tissue",
    },
    "male_reproductive": {
        "title": "Male Reproductive System (Prostate, Seminal Vesicles & Vas Deferens)",
        "modality": "Visible Human Male Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Prostate Gland", "Seminal Vesicles", "Vas Deferens & Ejaculatory Ducts"],
        "default_material": "soft_tissue",
    },
    "eye": {
        "title": "Human Eye Anatomy (Retina, Macula, Optic Disc, Iris & Cornea)",
        "modality": "Visible Human Female Ocular Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Cornea & Sclera", "Iris & Lens", "Retina, Macula Lutea, Fovea & Optic Disc"],
        "default_material": "ocular_tissue",
    },
    "spinal_cord": {
        "title": "Human Spinal Cord & Intervertebral Discs",
        "modality": "Visible Human Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Spinal Cord & Nerve Roots", "Intervertebral Fibrocartilage Discs"],
        "default_material": "soft_tissue",
    },
    "knee": {
        "title": "Human Knee Joint (Distal Femur, Menisci, Ligaments & Patella)",
        "modality": "Visible Human Knee Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Articular Cartilage & Menisci", "Cruciate Ligaments", "Femoral & Tibial Condyles"],
        "default_material": "cortical_bone",
    },
    "small_intestine": {
        "title": "Human Small Intestine (Duodenum, Jejunum & Ileum)",
        "modality": "Visible Human Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Duodenal Loop", "Jejunal Coils", "Ileocecal Junction"],
        "default_material": "visceral_organ",
    },
    "mouth_larynx": {
        "title": "Human Oral Cavity, Pharynx & Laryngeal Cartilages",
        "modality": "Visible Human Aerodigestive Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Oral Cavity & Tongue", "Epiglottis & Thyroid Cartilage", "Vocal Folds"],
        "default_material": "soft_tissue",
    },
    "skin_layers": {
        "title": "Human Integumentary & Cutaneous Surface Reference",
        "modality": "Visible Human Integumentary Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Epidermal / Dermal Surface Envelope & Anatomical Regions"],
        "default_material": "soft_tissue",
    },
    "vasculature_hra": {
        "title": "Human Systemic Arterial & Venous Blood Vasculature",
        "modality": "Visible Human Vascular Reference Atlas 3D Reconstruction",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Arterial Trunk & Branches", "Venous Return Network"],
        "default_material": "living_myocardium",
    },
    "glomerulus": {
        "title": "Kidney Glomerulus 3D Functional Tissue Unit (Podocytes & Capillary Tuft)",
        "modality": "HuBMAP HRA v2.5 3D Functional Tissue Unit (FTU)",
        "source": "HuBMAP Human Reference Atlas (HRA v2.5, CC BY 4.0)",
        "structures": ["Glomerular Capillary Tuft", "Podocytes", "Afferent & Efferent Arterioles"],
        "default_material": "renal_parenchyma",
    },
}


def get_available_clinical_organs() -> List[str]:
    """Returns list of all available clinical 3D organs."""
    return list(_ORGAN_METADATA.keys())


def get_organ_metadata(organ: str) -> Dict[str, Any]:
    """Retrieves clinical scan modality, provenance, and anatomical structures for an organ."""
    key = resolve_organ_key(organ)
    if key in _ORGAN_METADATA:
        return dict(_ORGAN_METADATA[key])
    return {
        "title": organ.title(),
        "modality": "Clinical CT/MRI Scan",
        "source": "Open-Source Medical Scan Repository",
        "structures": ["Anatomical Surface"],
        "default_material": "realistic",
    }


_MATERIAL_FACTORIES: Dict[str, Callable[[], GL3DMaterial]] = {
    "living_myocardium": GL3DMaterial.living_myocardium,
    "cerebral_cortex": GL3DMaterial.cerebral_cortex,
    "cortical_bone": GL3DMaterial.cortical_bone,
    "living_lung": lambda: GL3DMaterial(
        ambient=0.22, specular_strength=0.75, shininess=28.0, roughness=0.42, metallic=0.01,
        env_strength=0.45, wrap_diffuse=0.55, sss_strength=0.55, clearcoat=0.55,
        clearcoat_roughness=0.14, rim_strength=0.65, rim_color=(0.4, 0.75, 1.0),
        show_faces=True, show_wireframe=False,
    ),
    "visceral_organ": lambda: GL3DMaterial(
        ambient=0.24, specular_strength=0.85, shininess=35.0, roughness=0.35, metallic=0.02,
        env_strength=0.50, wrap_diffuse=0.40, sss_strength=0.50, clearcoat=0.65,
        clearcoat_roughness=0.12, rim_strength=0.55, rim_color=(0.95, 0.65, 0.50),
        show_faces=True, show_wireframe=False,
    ),
    "renal_parenchyma": lambda: GL3DMaterial(
        ambient=0.22, specular_strength=0.88, shininess=36.0, roughness=0.32, metallic=0.02,
        env_strength=0.52, wrap_diffuse=0.45, sss_strength=0.55, clearcoat=0.65,
        clearcoat_roughness=0.12, rim_strength=0.55, rim_color=(0.95, 0.55, 0.60),
        show_faces=True, show_wireframe=False,
    ),
    "ocular_tissue": lambda: GL3DMaterial(
        ambient=0.24, specular_strength=0.95, shininess=64.0, roughness=0.18, metallic=0.0,
        env_strength=0.65, wrap_diffuse=0.35, sss_strength=0.32, clearcoat=0.85,
        clearcoat_roughness=0.05, rim_strength=0.45, rim_color=(0.82, 0.92, 1.0),
        show_faces=True, show_wireframe=False,
    ),
    "soft_tissue": lambda: GL3DMaterial(
        ambient=0.24, specular_strength=0.72, shininess=28.0, roughness=0.38, metallic=0.0,
        env_strength=0.46, wrap_diffuse=0.42, sss_strength=0.45, clearcoat=0.45,
        clearcoat_roughness=0.16, rim_strength=0.45, rim_color=(0.95, 0.78, 0.78),
        show_faces=True, show_wireframe=False,
    ),
}


def load_clinical_asset(
    organ: str,
    material: Optional[GL3DMaterial] = None,
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> GL3DMesh:
    """Loads a clinical CT/MRI segmented organ mesh as a ModernGL-ready ``GL3DMesh``."""
    raw_key = organ.strip().lower()
    key = _ORGAN_ALIASES.get(raw_key, raw_key)
    if key not in _LOADED_CACHE:
        npz_file = os.path.join(_ASSETS_DIR, f"{key}.npz")
        if not os.path.isfile(npz_file):
            raise FileNotFoundError(
                f"Clinical anatomy scan asset '{key}.npz' not found in {_ASSETS_DIR}. "
                f"Available organs: {get_available_clinical_organs()}"
            )
        with np.load(npz_file) as data:
            if len(_LOADED_CACHE) >= _LOADED_CACHE_MAX:
                _LOADED_CACHE.popitem(last=False)
            part_map: Dict[int, Dict[str, str]] = {}
            if "part_id_keys" in data and "part_names" in data:
                pkeys = data["part_id_keys"]
                pnames = data["part_names"]
                poids = data["ontology_ids"] if "ontology_ids" in data else None
                for idx_k in range(len(pkeys)):
                    oid_str = str(poids[idx_k]) if (poids is not None and idx_k < len(poids)) else ""
                    part_map[int(pkeys[idx_k])] = {"name": str(pnames[idx_k]), "ontology_id": oid_str}
            _LOADED_CACHE[key] = {
                "verts": np.ascontiguousarray(data["verts"], dtype=np.float32),
                "normals": np.ascontiguousarray(data["normals"], dtype=np.float32),
                "faces": np.ascontiguousarray(data["faces"], dtype=np.uint32),
                "colors": np.ascontiguousarray(data["colors"], dtype=np.float32),
                "part_ids": np.ascontiguousarray(data["part_ids"], dtype=np.int32) if "part_ids" in data else None,
                "part_map": part_map,
                "mm_per_unit": float(data["mm_per_unit"]) if "mm_per_unit" in data else 1.0,
                "source_license": str(data["source_license"].item()) if "source_license" in data else "CC BY 4.0",
                "attribution": str(data["attribution"].item()) if "attribution" in data else _DEFAULT_ATTRIBUTION,
            }
    else:
        _LOADED_CACHE.move_to_end(key)

    raw = _LOADED_CACHE[key]
    faces = raw["faces"]
    if material is None:
        mat_type = _ORGAN_METADATA.get(key, {}).get("default_material", "realistic")
        factory = _MATERIAL_FACTORIES.get(mat_type, GL3DMaterial.realistic)
        material = factory()

    mesh = GL3DMesh(
        verts=raw["verts"].copy(),
        normals=raw["normals"].copy(),
        colors=raw["colors"].copy(),
        indices=faces.flatten(),
        material=material,
        pos=pos,
        rot=rot,
        scale=scale,
    )
    mesh._anatomy_organ_key = key
    mesh._anatomy_faces = faces
    mesh._anatomy_part_ids = raw["part_ids"]
    mesh._anatomy_part_map = dict(raw["part_map"])
    mesh._anatomy_mm_per_unit = raw["mm_per_unit"]
    mesh._anatomy_license = raw["source_license"]
    mesh._anatomy_attribution = raw["attribution"]
    return mesh
