"""Anatomical BodyParts3D (NBDC Release 4.0, CC BY 4.0) FMA structure specs."""

from typing import Any, Dict, List, Tuple

__all__ = ["get_full_anatomy_structure_specs", "get_standalone_organ_specs"]

_BONE_COLOR = [0.93, 0.90, 0.83, 1.0]
_CARTILAGE_COLOR = [0.75, 0.88, 0.92, 1.0]


def _cranium_cervical_specs() -> List[Dict[str, Any]]:
    """Returns skull and C1-C7 cervical spine FMA specifications."""
    return [
        {"fma": "FMA52734", "name": "Frontal Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 10},
        {"fma": "FMA52735", "name": "Occipital Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 11},
        {"fma": "FMA52788", "name": "Right Parietal Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 12},
        {"fma": "FMA52789", "name": "Left Parietal Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 13},
        {"fma": "FMA52738", "name": "Right Temporal Bone", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 14},
        {"fma": "FMA52739", "name": "Left Temporal Bone", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 15},
        {"fma": "FMA52736", "name": "Sphenoid Bone", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 16},
        {"fma": "FMA52748", "name": "Mandible", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 17},
        {"fma": "FMA53649", "name": "Right Maxilla", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 18},
        {"fma": "FMA53650", "name": "Left Maxilla", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 19},
        {"fma": "FMA52892", "name": "Right Zygomatic Bone", "color": _BONE_COLOR, "voxel": 2.4, "part_id": 20},
        {"fma": "FMA52893", "name": "Left Zygomatic Bone", "color": _BONE_COLOR, "voxel": 2.4, "part_id": 21},
        {"fma": "FMA53647", "name": "Right Nasal Bone", "color": _BONE_COLOR, "voxel": 2.0, "part_id": 22},
        {"fma": "FMA53648", "name": "Left Nasal Bone", "color": _BONE_COLOR, "voxel": 2.0, "part_id": 23},
        {"fma": "FMA12519", "name": "C1 Atlas", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 24},
        {"fma": "FMA12520", "name": "C2 Axis (Dens)", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 25},
        {"fma": "FMA12521", "name": "C3 Vertebra", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 26},
        {"fma": "FMA12522", "name": "C4 Vertebra", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 27},
        {"fma": "FMA12523", "name": "C5 Vertebra", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 28},
        {"fma": "FMA12524", "name": "C6 Vertebra", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 29},
        {"fma": "FMA12525", "name": "C7 Vertebra Prominens", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 30},
        {"fma": "FMA52749", "name": "Hyoid Bone", "color": _BONE_COLOR, "voxel": 2.0, "part_id": 31},
    ]


def _thorax_and_spine_specs() -> List[Dict[str, Any]]:
    """Returns sternum, clavicles, scapulae, 12 rib pairs, T1-L5 spine, and pelvic girdle specs."""
    specs = [
        {"fma": "FMA7487", "name": "Sternum Body", "color": _BONE_COLOR, "voxel": 2.5, "part_id": 32},
        {"fma": "FMA13322", "name": "Right Clavicle", "color": _BONE_COLOR, "voxel": 2.4, "part_id": 33},
        {"fma": "FMA13323", "name": "Left Clavicle", "color": _BONE_COLOR, "voxel": 2.4, "part_id": 34},
        {"fma": "FMA13395", "name": "Right Scapula", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 35},
        {"fma": "FMA13396", "name": "Left Scapula", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 36},
        {
            "fma": ("FMA8005", "FMA8031", "FMA8058", "FMA8167", "FMA8112", "FMA8221", "FMA8275"),
            "name": "Left Costal Cartilages",
            "color": _CARTILAGE_COLOR,
            "voxel": 2.5,
            "part_id": 37,
        },
        {
            "fma": ("FMA7875", "FMA7886", "FMA7913", "FMA7976", "FMA8070", "FMA8194", "FMA8248"),
            "name": "Right Costal Cartilages",
            "color": _CARTILAGE_COLOR,
            "voxel": 2.5,
            "part_id": 38,
        },
    ]
    rib_fmas = (
        ("FMA7857", "FMA7987", "1st Rib"), ("FMA7882", "FMA8012", "2nd Rib"),
        ("FMA7909", "FMA8039", "3rd Rib"), ("FMA7957", "FMA8148", "4th Rib"),
        ("FMA8066", "FMA8093", "5th Rib"), ("FMA8175", "FMA8202", "6th Rib"),
        ("FMA8229", "FMA8256", "7th Rib"), ("FMA8283", "FMA8310", "8th Rib"),
        ("FMA8364", "FMA8391", "9th Rib"), ("FMA8445", "FMA8472", "10th Rib"),
        ("FMA8531", "FMA8532", "11th Rib"), ("FMA8533", "FMA8534", "12th Rib"),
    )
    for idx, (rfma, lfma, rname) in enumerate(rib_fmas):
        specs.append({"fma": rfma, "name": f"Right {rname}", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 40 + idx * 2})
        specs.append({"fma": lfma, "name": f"Left {rname}", "color": _BONE_COLOR, "voxel": 2.2, "part_id": 41 + idx * 2})
    thoracic_lumbar = (
        ("FMA9165", "T1", 2.4, 70), ("FMA9187", "T2", 2.4, 71), ("FMA9209", "T3", 2.4, 72),
        ("FMA9248", "T4", 2.4, 73), ("FMA9922", "T5", 2.4, 74), ("FMA9945", "T6", 2.4, 75),
        ("FMA9968", "T7", 2.4, 76), ("FMA9991", "T8", 2.4, 77), ("FMA10014", "T9", 2.4, 78),
        ("FMA10037", "T10", 2.4, 79), ("FMA10059", "T11", 2.4, 80), ("FMA10081", "T12", 2.4, 81),
        ("FMA13072", "L1", 2.6, 82), ("FMA13073", "L2", 2.6, 83), ("FMA13074", "L3", 2.6, 84),
        ("FMA13075", "L4", 2.6, 85), ("FMA13076", "L5", 2.6, 86),
    )
    for fma, lbl, vox, pid in thoracic_lumbar:
        specs.append({"fma": fma, "name": f"{lbl} Vertebra", "color": _BONE_COLOR, "voxel": vox, "part_id": pid})
    specs.extend([
        {"fma": "FMA16202", "name": "Sacrum", "color": _BONE_COLOR, "voxel": 2.8, "part_id": 90},
        {"fma": "FMA16586", "name": "Right Hip Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 91},
        {"fma": "FMA16587", "name": "Left Hip Bone", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 92},
    ])
    return specs


def _arm_and_wrist_specs() -> List[Dict[str, Any]]:
    """Returns long arm bones, carpals, and metacarpal FMA specifications."""
    return [
        {"fma": "FMA23130", "name": "Right Humerus", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 100},
        {"fma": "FMA23131", "name": "Left Humerus", "color": _BONE_COLOR, "voxel": 3.0, "part_id": 101},
        {"fma": "FMA23464", "name": "Right Radius", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 102},
        {"fma": "FMA23465", "name": "Left Radius", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 103},
        {"fma": "FMA23467", "name": "Right Ulna", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 104},
        {"fma": "FMA23468", "name": "Left Ulna", "color": _BONE_COLOR, "voxel": 2.6, "part_id": 105},
        {"fma": "FMA24435", "name": "Right Scaphoid", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 200},
        {"fma": "FMA24437", "name": "Right Lunate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 201},
        {"fma": "FMA24439", "name": "Right Triquetral", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 202},
        {"fma": "FMA24441", "name": "Right Pisiform", "color": _BONE_COLOR, "voxel": 1.4, "part_id": 203},
        {"fma": "FMA24443", "name": "Right Trapezium", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 204},
        {"fma": "FMA23725", "name": "Right Trapezoid", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 205},
        {"fma": "FMA24446", "name": "Right Capitate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 206},
        {"fma": "FMA24448", "name": "Right Hamate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 207},
        {"fma": "FMA24436", "name": "Left Scaphoid", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 208},
        {"fma": "FMA24438", "name": "Left Lunate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 209},
        {"fma": "FMA24440", "name": "Left Triquetral", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 210},
        {"fma": "FMA24442", "name": "Left Pisiform", "color": _BONE_COLOR, "voxel": 1.4, "part_id": 211},
        {"fma": "FMA24444", "name": "Left Trapezium", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 212},
        {"fma": "FMA24445", "name": "Left Trapezoid", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 213},
        {"fma": "FMA24447", "name": "Left Capitate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 214},
        {"fma": "FMA24449", "name": "Left Hamate", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 215},
        {"fma": "FMA24464", "name": "Right 1st Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 216},
        {"fma": "FMA24466", "name": "Right 2nd Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 217},
        {"fma": "FMA24468", "name": "Right 3rd Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 218},
        {"fma": "FMA24470", "name": "Right 4th Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 219},
        {"fma": "FMA24472", "name": "Right 5th Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 220},
        {"fma": "FMA24465", "name": "Left 1st Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 221},
        {"fma": "FMA24467", "name": "Left 2nd Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 222},
        {"fma": "FMA24469", "name": "Left 3rd Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 223},
        {"fma": "FMA24471", "name": "Left 4th Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 224},
        {"fma": "FMA24473", "name": "Left 5th Metacarpal", "color": _BONE_COLOR, "voxel": 1.5, "part_id": 225},
    ]


def _finger_phalanges_specs() -> List[Dict[str, Any]]:
    """Returns bilateral proximal, middle, and distal finger phalanges FMA specs."""
    entries = (
        ("FMA24450", "Right Thumb Proximal Phalanx", 1.3, 226), ("FMA24459", "Right Thumb Distal Phalanx", 1.2, 227),
        ("FMA24451", "Right Index Proximal Phalanx", 1.3, 228), ("FMA24455", "Right Index Middle Phalanx", 1.2, 229),
        ("FMA24460", "Right Index Distal Phalanx", 1.2, 230), ("FMA24452", "Right Middle Proximal Phalanx", 1.3, 231),
        ("FMA24456", "Right Middle Middle Phalanx", 1.2, 232), ("FMA24461", "Right Middle Distal Phalanx", 1.2, 233),
        ("FMA24453", "Right Ring Proximal Phalanx", 1.3, 234), ("FMA24457", "Right Ring Middle Phalanx", 1.2, 235),
        ("FMA24462", "Right Ring Distal Phalanx", 1.2, 236), ("FMA24454", "Right Little Proximal Phalanx", 1.3, 237),
        ("FMA24458", "Right Little Middle Phalanx", 1.2, 238), ("FMA24463", "Right Little Distal Phalanx", 1.2, 239),
        ("FMA65470", "Left Thumb Proximal Phalanx", 1.3, 240), ("FMA23951", "Left Thumb Distal Phalanx", 1.2, 241),
        ("FMA71915", "Left Index Proximal Phalanx", 1.3, 242), ("FMA23938", "Left Index Middle Phalanx", 1.2, 243),
        ("FMA23953", "Left Index Distal Phalanx", 1.2, 244), ("FMA71908", "Left Middle Proximal Phalanx", 1.3, 245),
        ("FMA23940", "Left Middle Middle Phalanx", 1.2, 246), ("FMA23955", "Left Middle Distal Phalanx", 1.2, 247),
        ("FMA71916", "Left Ring Proximal Phalanx", 1.3, 248), ("FMA23942", "Left Ring Middle Phalanx", 1.2, 249),
        ("FMA23957", "Left Ring Distal Phalanx", 1.2, 250), ("FMA66791", "Left Little Proximal Phalanx", 1.3, 251),
        ("FMA23944", "Left Little Middle Phalanx", 1.2, 252), ("FMA23959", "Left Little Distal Phalanx", 1.2, 253),
    )
    return [{"fma": f, "name": n, "color": _BONE_COLOR, "voxel": v, "part_id": p} for f, n, v, p in entries]


def _leg_and_tarsal_specs() -> List[Dict[str, Any]]:
    """Returns bilateral femur, patella, tibia, fibula, tarsal, and metatarsal FMA specs."""
    entries = (
        ("FMA24474", "Right Femur", 3.2, 110), ("FMA24475", "Left Femur", 3.2, 111),
        ("FMA24486", "Right Patella", 2.2, 112), ("FMA24487", "Left Patella", 2.2, 113),
        ("FMA24477", "Right Tibia", 3.0, 114), ("FMA24478", "Left Tibia", 3.0, 115),
        ("FMA24480", "Right Fibula", 2.6, 116), ("FMA24481", "Left Fibula", 2.6, 117),
        ("FMA24482", "Right Talus", 1.8, 260), ("FMA24497", "Right Calcaneus (Heel)", 2.0, 261),
        ("FMA24500", "Right Navicular", 1.6, 262), ("FMA24528", "Right Cuboid", 1.6, 263),
        ("FMA24521", "Right Medial Cuneiform", 1.5, 264), ("FMA24523", "Right Intermediate Cuneiform", 1.5, 265),
        ("FMA24525", "Right Lateral Cuneiform", 1.5, 266), ("FMA24483", "Left Talus", 1.8, 267),
        ("FMA24498", "Left Calcaneus (Heel)", 2.0, 268), ("FMA24501", "Left Navicular", 1.6, 269),
        ("FMA24529", "Left Cuboid", 1.6, 270), ("FMA24522", "Left Medial Cuneiform", 1.5, 271),
        ("FMA24524", "Left Intermediate Cuneiform", 1.5, 272), ("FMA24526", "Left Lateral Cuneiform", 1.5, 273),
        ("FMA24507", "Right 1st Metatarsal", 1.6, 274), ("FMA24509", "Right 2nd Metatarsal", 1.6, 275),
        ("FMA24511", "Right 3rd Metatarsal", 1.6, 276), ("FMA24513", "Right 4th Metatarsal", 1.6, 277),
        ("FMA24515", "Right 5th Metatarsal", 1.6, 278), ("FMA24508", "Left 1st Metatarsal", 1.6, 279),
        ("FMA24510", "Left 2nd Metatarsal", 1.6, 280), ("FMA24512", "Left 3rd Metatarsal", 1.6, 281),
        ("FMA24514", "Left 4th Metatarsal", 1.6, 282), ("FMA24516", "Left 5th Metatarsal", 1.6, 283),
    )
    return [{"fma": f, "name": n, "color": _BONE_COLOR, "voxel": v, "part_id": p} for f, n, v, p in entries]


def _toe_phalanges_specs() -> List[Dict[str, Any]]:
    """Returns bilateral proximal, middle, and distal toe phalanges FMA specs."""
    entries = (
        ("FMA43253", "Right Big Toe Proximal Phalanx", 1.3, 284), ("FMA32650", "Right Big Toe Distal Phalanx", 1.2, 285),
        ("FMA32634", "Right 2nd Toe Proximal Phalanx", 1.3, 286), ("FMA32642", "Right 2nd Toe Middle Phalanx", 1.2, 287),
        ("FMA32652", "Right 2nd Toe Distal Phalanx", 1.2, 288), ("FMA32636", "Right 3rd Toe Proximal Phalanx", 1.3, 289),
        ("FMA32644", "Right 3rd Toe Middle Phalanx", 1.2, 290), ("FMA32654", "Right 3rd Toe Distal Phalanx", 1.2, 291),
        ("FMA32638", "Right 4th Toe Proximal Phalanx", 1.3, 292), ("FMA32646", "Right 4th Toe Middle Phalanx", 1.2, 293),
        ("FMA32656", "Right 4th Toe Distal Phalanx", 1.2, 294), ("FMA32640", "Right Little Toe Proximal Phalanx", 1.3, 295),
        ("FMA230986", "Right Little Toe Middle Phalanx", 1.2, 296), ("FMA32658", "Right Little Toe Distal Phalanx", 1.2, 297),
        ("FMA43254", "Left Big Toe Proximal Phalanx", 1.3, 298), ("FMA32651", "Left Big Toe Distal Phalanx", 1.2, 299),
        ("FMA32635", "Left 2nd Toe Proximal Phalanx", 1.3, 300), ("FMA32643", "Left 2nd Toe Middle Phalanx", 1.2, 301),
        ("FMA32653", "Left 2nd Toe Distal Phalanx", 1.2, 302), ("FMA32637", "Left 3rd Toe Proximal Phalanx", 1.3, 303),
        ("FMA32645", "Left 3rd Toe Middle Phalanx", 1.2, 304), ("FMA32655", "Left 3rd Toe Distal Phalanx", 1.2, 305),
        ("FMA32639", "Left 4th Toe Proximal Phalanx", 1.3, 306), ("FMA32647", "Left 4th Toe Middle Phalanx", 1.2, 307),
        ("FMA32657", "Left 4th Toe Distal Phalanx", 1.2, 308), ("FMA32641", "Left Little Toe Proximal Phalanx", 1.3, 309),
        ("FMA230988", "Left Little Toe Middle Phalanx", 1.2, 310), ("FMA32659", "Left Little Toe Distal Phalanx", 1.2, 311),
    )
    return [{"fma": f, "name": n, "color": _BONE_COLOR, "voxel": v, "part_id": p} for f, n, v, p in entries]


def _visceral_organ_specs() -> List[Dict[str, Any]]:
    """Returns internal neurocranial, cardiovascular, pulmonary, digestive, and renal FMA specs."""
    entries = (
        ("FMA62000", "Cerebral Hemispheres", [0.92, 0.76, 0.80, 1.0], 2.8, 150),
        ("FMA67944", "Cerebellum", [0.88, 0.70, 0.75, 1.0], 2.2, 151),
        (("FMA73703", "FMA73704"), "Heart (Myocardium)", [0.86, 0.22, 0.26, 1.0], 2.4, 160),
        ("FMA3736", "Ascending Aorta", [0.95, 0.28, 0.28, 1.0], 1.8, 161),
        ("FMA3768", "Aortic Arch", [0.95, 0.28, 0.28, 1.0], 1.8, 162),
        ("FMA3784", "Descending Aorta", [0.95, 0.28, 0.28, 1.0], 1.8, 163),
        ("FMA7394", "Trachea", [0.60, 0.80, 0.95, 1.0], 1.8, 170),
        ("FMA7409", "Bronchial Tree", [0.55, 0.75, 0.92, 1.0], 1.6, 171),
        ("FMA7333", "Right Lung Upper Lobe", [0.75, 0.86, 0.94, 0.85], 2.6, 172),
        ("FMA7383", "Right Lung Middle Lobe", [0.72, 0.84, 0.92, 0.85], 2.4, 173),
        ("FMA7337", "Right Lung Lower Lobe", [0.70, 0.82, 0.90, 0.85], 2.6, 174),
        ("FMA7370", "Left Lung Upper Lobe", [0.75, 0.86, 0.94, 0.85], 2.6, 175),
        ("FMA7371", "Left Lung Lower Lobe", [0.70, 0.82, 0.90, 0.85], 2.6, 176),
        ("FMA7131", "Esophagus", [0.90, 0.60, 0.55, 1.0], 1.8, 180),
        ("FMA7197", "Liver", [0.72, 0.28, 0.22, 1.0], 2.8, 181),
        ("FMA7202", "Gallbladder", [0.22, 0.82, 0.45, 1.0], 1.5, 182),
        ("FMA7148", "Stomach", [0.92, 0.62, 0.50, 1.0], 2.4, 183),
        ("FMA7196", "Spleen", [0.65, 0.20, 0.40, 1.0], 1.8, 184),
        ("FMA7198", "Pancreas", [0.95, 0.80, 0.45, 1.0], 1.8, 185),
        ("FMA7206", "Duodenum", [0.90, 0.70, 0.55, 1.0], 1.8, 186),
        (("FMA14541", "FMA14545", "FMA14546", "FMA14547"), "Colon", [0.88, 0.68, 0.52, 1.0], 2.8, 187),
        ("FMA14544", "Rectum", [0.85, 0.65, 0.50, 1.0], 2.0, 188),
        ("FMA7204", "Right Kidney", [0.68, 0.20, 0.24, 1.0], 1.8, 190),
        ("FMA7205", "Left Kidney", [0.68, 0.20, 0.24, 1.0], 1.8, 191),
        ("FMA15571", "Right Ureter", [0.30, 0.85, 0.80, 1.0], 1.4, 192),
        ("FMA15572", "Left Ureter", [0.30, 0.85, 0.80, 1.0], 1.4, 193),
        ("FMA15900", "Urinary Bladder", [0.92, 0.70, 0.42, 1.0], 1.8, 194),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def get_full_anatomy_structure_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns 193 skeletal and 220 combined clinical structure FMA specs in canonical DBCLS register."""
    complete_skeleton = (
        _cranium_cervical_specs()
        + _thorax_and_spine_specs()
        + _arm_and_wrist_specs()
        + _finger_phalanges_specs()
        + _leg_and_tarsal_specs()
        + _toe_phalanges_specs()
    )
    translucent_skeleton = [{**spec, "color": [0.93, 0.90, 0.83, 0.65]} for spec in complete_skeleton]
    return complete_skeleton, translucent_skeleton + _visceral_organ_specs()


def _heart_organ_specs() -> List[Dict[str, Any]]:
    """Returns detailed 19-part cardiac anatomy specs for ``heart.npz``."""
    entries = (
        (("FMA73703", "FMA73704"), "Myocardium (4 Chambers)", [0.86, 0.22, 0.26, 1.0], 1.6, 1),
        ("FMA3736", "Ascending Aorta", [0.95, 0.28, 0.28, 1.0], 1.4, 2),
        ("FMA3768", "Aortic Arch", [0.98, 0.32, 0.30, 1.0], 1.4, 3),
        ("FMA3784", "Descending Thoracic Aorta", [0.92, 0.26, 0.26, 1.0], 1.6, 4),
        ("FMA8612", "Pulmonary Arterial Trunk", [0.22, 0.55, 0.88, 1.0], 1.4, 5),
        ("FMA4720", "Superior Vena Cava", [0.20, 0.48, 0.82, 1.0], 1.4, 6),
        ("FMA10951", "Inferior Vena Cava", [0.18, 0.45, 0.78, 1.0], 1.5, 7),
        ("FMA3855", "Left Main Coronary Artery", [1.00, 0.40, 0.20, 1.0], 0.9, 8),
        ("FMA3862", "LAD Coronary Artery", [1.00, 0.35, 0.15, 1.0], 0.9, 9),
        ("FMA3895", "Left Circumflex Artery", [1.00, 0.45, 0.22, 1.0], 0.9, 10),
        ("FMA3802", "Right Coronary Artery", [1.00, 0.42, 0.18, 1.0], 0.9, 11),
        ("FMA3840", "Posterior Descending Artery", [1.00, 0.48, 0.25, 1.0], 0.9, 12),
        ("FMA3818", "Acute Marginal Coronary Branch", [1.00, 0.40, 0.20, 1.0], 0.9, 13),
        ("FMA4707", "Great Cardiac Vein", [0.15, 0.60, 0.95, 1.0], 0.9, 14),
        ("FMA4706", "Coronary Sinus", [0.18, 0.52, 0.88, 1.0], 0.9, 15),
        ("FMA7234", "Tricuspid Valve", [0.92, 0.90, 0.75, 1.0], 1.0, 16),
        ("FMA7235", "Mitral Valve", [0.94, 0.92, 0.78, 1.0], 1.0, 17),
        ("FMA7259", "Right Ventricular Papillary Muscles", [0.82, 0.25, 0.28, 1.0], 1.0, 18),
        ("FMA9352", "Left Ventricular Papillary Muscles", [0.82, 0.25, 0.28, 1.0], 1.0, 19),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def _brain_organ_specs() -> List[Dict[str, Any]]:
    """Returns 14-part neuroanatomical specs for ``brain.npz``."""
    entries = (
        ("FMA62000", "Cerebral Hemispheres", [0.88, 0.74, 0.76, 1.0], 1.8, 1),
        ("FMA67944", "Cerebellum", [0.82, 0.65, 0.68, 1.0], 1.5, 2),
        ("FMA67943", "Pons", [0.92, 0.86, 0.80, 1.0], 1.2, 3),
        ("FMA62004", "Medulla Oblongata", [0.90, 0.84, 0.78, 1.0], 1.2, 4),
        ("FMA78450", "Left Lateral Ventricle", [0.25, 0.85, 1.00, 1.0], 1.0, 5),
        ("FMA78449", "Right Lateral Ventricle", [0.25, 0.85, 1.00, 1.0], 1.0, 6),
        ("FMA78454", "Third Ventricle", [0.30, 0.88, 1.00, 1.0], 0.9, 7),
        ("FMA78467", "Cerebral Aqueduct", [0.35, 0.90, 1.00, 1.0], 0.9, 8),
        ("FMA78469", "Fourth Ventricle", [0.28, 0.86, 1.00, 1.0], 0.9, 9),
        ("FMA258714", "Right Thalamus", [0.96, 0.78, 0.38, 1.0], 1.0, 10),
        ("FMA258716", "Left Thalamus", [0.96, 0.78, 0.38, 1.0], 1.0, 11),
        ("FMA72713", "Right Hippocampus", [0.98, 0.60, 0.30, 1.0], 0.9, 12),
        ("FMA72714", "Left Hippocampus", [0.98, 0.60, 0.30, 1.0], 0.9, 13),
        ("FMA61934", "Choroid Plexus", [0.95, 0.85, 0.45, 1.0], 1.0, 14),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def _skull_organ_specs() -> List[Dict[str, Any]]:
    """Returns 23-part craniofacial + cervical spine + thyroid cartilage specs for ``skull.npz``."""
    specs = []
    for idx, s in enumerate(_cranium_cervical_specs(), start=1):
        specs.append({**s, "voxel": max(1.4, s["voxel"] * 0.65), "part_id": idx})
    specs.append({"fma": "FMA55099", "name": "Thyroid Cartilage", "color": [0.78, 0.85, 0.90, 1.0], "voxel": 1.4, "part_id": 23})
    return specs


def _lungs_organ_specs() -> List[Dict[str, Any]]:
    """Returns 7-part pulmonary specs for ``lungs.npz``."""
    entries = (
        ("FMA7333", "Right Lung Upper Lobe", [0.82, 0.88, 0.94, 1.0], 1.6, 1),
        ("FMA7383", "Right Lung Middle Lobe", [0.80, 0.86, 0.92, 1.0], 1.5, 2),
        ("FMA7337", "Right Lung Lower Lobe", [0.78, 0.84, 0.90, 1.0], 1.6, 3),
        ("FMA7370", "Left Lung Upper Lobe", [0.82, 0.88, 0.94, 1.0], 1.6, 4),
        ("FMA7371", "Left Lung Lower Lobe", [0.78, 0.84, 0.90, 1.0], 1.6, 5),
        ("FMA7394", "Trachea", [0.60, 0.80, 0.95, 1.0], 1.2, 6),
        ("FMA7409", "Bronchial Tree", [0.55, 0.75, 0.92, 1.0], 1.1, 7),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def _abdomen_organ_specs() -> List[Dict[str, Any]]:
    """Returns 9-part abdominal viscera specs for ``abdomen.npz``."""
    entries = (
        ("FMA7197", "Liver", [0.72, 0.28, 0.22, 1.0], 1.8, 1),
        ("FMA7202", "Gallbladder", [0.22, 0.78, 0.45, 1.0], 1.1, 2),
        ("FMA7148", "Stomach", [0.92, 0.62, 0.50, 1.0], 1.6, 3),
        ("FMA7196", "Spleen", [0.65, 0.20, 0.40, 1.0], 1.3, 4),
        ("FMA7198", "Pancreas", [0.95, 0.80, 0.45, 1.0], 1.3, 5),
        ("FMA7206", "Duodenum", [0.90, 0.70, 0.55, 1.0], 1.3, 6),
        (("FMA14541", "FMA14545", "FMA14546", "FMA14547"), "Colon", [0.88, 0.68, 0.52, 1.0], 1.8, 7),
        ("FMA14544", "Rectum", [0.85, 0.65, 0.50, 1.0], 1.4, 8),
        ("FMA7131", "Esophagus", [0.90, 0.60, 0.55, 1.0], 1.4, 9),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def _kidneys_organ_specs() -> List[Dict[str, Any]]:
    """Returns 5-part renal/urinary specs for ``kidneys.npz``."""
    entries = (
        ("FMA7204", "Right Kidney", [0.68, 0.20, 0.24, 1.0], 1.4, 1),
        ("FMA7205", "Left Kidney", [0.68, 0.20, 0.24, 1.0], 1.4, 2),
        ("FMA15571", "Right Ureter", [0.30, 0.82, 0.78, 1.0], 1.1, 3),
        ("FMA15572", "Left Ureter", [0.30, 0.82, 0.78, 1.0], 1.1, 4),
        ("FMA15900", "Urinary Bladder", [0.92, 0.70, 0.42, 1.0], 1.4, 5),
    )
    return [{"fma": f, "name": n, "color": c, "voxel": v, "part_id": p} for f, n, c, v, p in entries]


def get_standalone_organ_specs(organ: str) -> List[Dict[str, Any]]:
    """Returns standalone organ structure specs for ``heart``, ``brain``, ``skull``, ``lungs``, ``abdomen``, or ``kidneys``."""
    builders = {
        "heart": _heart_organ_specs,
        "brain": _brain_organ_specs,
        "skull": _skull_organ_specs,
        "lungs": _lungs_organ_specs,
        "abdomen": _abdomen_organ_specs,
        "kidneys": _kidneys_organ_specs,
    }
    key = organ.strip().lower()
    if key not in builders:
        raise ValueError(f"Unknown standalone organ '{organ}'. Expected one of: {sorted(builders)}")
    return builders[key]()
