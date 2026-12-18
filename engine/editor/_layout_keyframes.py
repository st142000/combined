"""Keyframe extraction, evaluation, and layout override application helpers for SceneLayout."""

import os
from typing import Any, Callable, Dict, List, Optional

from engine.editor._layout_presets import EASING_MAP, ease_in_out_quad, interpolate_value

__all__ = [
    "normalize_keyframes",
    "add_layout_keyframe",
    "remove_layout_keyframe",
    "capture_live_keyframe_props",
    "evaluate_keyframes_at_frame",
    "apply_layout_to_scene",
]


def add_layout_keyframe(
    layout: Any, item_name: str, frame: int, properties: Optional[Dict[str, Any]], ease: str
) -> Dict[str, Any]:
    """Adds or updates a keyframe snapshot inside layout.data for item_name at frame."""
    if item_name not in layout.data or not isinstance(layout.data[item_name], dict):
        layout.data[item_name] = {}
    frame = int(frame)
    if properties is None:
        properties = capture_live_keyframe_props(layout, item_name)
    kf_dict = {"frame": frame, "ease": ease, **{k: v for k, v in properties.items() if k not in ("frame", "ease")}}
    kfs = layout.get_keyframes(item_name)
    idx = next((i for i, k in enumerate(kfs) if k["frame"] == frame), None)
    if idx is not None:
        kfs[idx].update(kf_dict)
    else:
        kfs.append(kf_dict)
    kfs.sort(key=lambda x: x["frame"])
    layout.data[item_name]["keyframes"] = kfs
    layout.dirty = True
    return kf_dict


def remove_layout_keyframe(layout: Any, item_name: str, frame: int) -> bool:
    """Removes a keyframe at the given frame for item_name; returns True if removed."""
    kfs = layout.get_keyframes(item_name)
    if not kfs:
        return False
    new_kfs = [k for k in kfs if k["frame"] != int(frame)]
    if len(new_kfs) == len(kfs):
        return False
    if new_kfs:
        layout.data[item_name]["keyframes"] = new_kfs
    else:
        layout.data[item_name].pop("keyframes", None)
    layout.dirty = True
    return True


def normalize_keyframes(item_data: Any) -> List[Dict[str, Any]]:
    """Returns sorted, integer-indexed keyframe dicts extracted from item layout data."""
    raw_kfs = item_data.get("keyframes") if isinstance(item_data, dict) else None
    if not raw_kfs:
        return []
    entries = raw_kfs if isinstance(raw_kfs, list) else [{"frame": k, **v} for k, v in raw_kfs.items() if isinstance(v, dict)]
    normalized: List[Dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, dict) and "frame" in entry:
            try:
                d = dict(entry)
                d["frame"] = int(entry["frame"])
                normalized.append(d)
            except (TypeError, ValueError):
                pass
    normalized.sort(key=lambda x: x["frame"])
    return normalized


def capture_live_keyframe_props(layout: Any, item_name: str) -> Dict[str, Any]:
    """Captures current layout values and live object properties for a keyframe."""
    captured = {k: v for k, v in layout.data[item_name].items() if k not in ("keyframes", "ease")}
    item = layout.registered_items.get(item_name) if hasattr(layout, "registered_items") else None
    inst = item.get("instance") or item.get("target") or item.get("obj") or item.get("mobject") if item else getattr(layout.scene, item_name, None)
    if inst is None:
        return captured
    if hasattr(inst, "x") and hasattr(inst, "y"):
        captured["x"], captured["y"] = round(float(inst.x), 1), round(float(inst.y), 1)
    for pk in ("rotation", "wavelength", "amplitude", "speed", "stroke", "opacity", "sigma", "angle", "k", "c", "rest_len", "radius"):
        if hasattr(inst, pk):
            val = getattr(inst, pk)
            if isinstance(val, (int, float)):
                captured[pk] = round(float(val), 2)
            elif isinstance(val, (tuple, list)):
                captured[pk] = val
    return captured


def evaluate_keyframes_at_frame(kfs: List[Dict[str, Any]], base: Dict[str, Any], frame: int) -> Dict[str, Any]:
    """Evaluates eased property dictionary from keyframe list at target frame."""
    if not kfs:
        return {k: v for k, v in base.items() if k != "keyframes"}
    frame = int(frame)
    if frame <= kfs[0]["frame"] or frame >= kfs[-1]["frame"]:
        edge = kfs[0] if frame <= kfs[0]["frame"] else kfs[-1]
        return {**base, **{k: v for k, v in edge.items() if k not in ("frame", "ease")}}

    kf_a, kf_b = next(
        ((kfs[i], kfs[i + 1]) for i in range(len(kfs) - 1) if kfs[i]["frame"] <= frame <= kfs[i + 1]["frame"]),
        (kfs[0], kfs[-1]),
    )
    linear_t = max(0.0, min(1.0, (frame - kf_a["frame"]) / float(max(1, kf_b["frame"] - kf_a["frame"]))))
    t = EASING_MAP.get(str(kf_a.get("ease", "easeInOutQuad")).lower().replace("_", ""), ease_in_out_quad)(linear_t)

    result = dict(base)
    for k in (set(kf_a.keys()) | set(kf_b.keys())) - {"frame", "ease"}:
        va, vb = kf_a.get(k, base.get(k)), kf_b.get(k, base.get(k, kf_a.get(k)))
        result[k] = interpolate_value(va, vb, t) if (va is not None and vb is not None) else (vb if vb is not None else va)
    return result


def apply_single_object_props(layout: Any, attr_name: str, inst: Any, props: Dict[str, Any]) -> None:
    """Applies coordinate and parameter dictionary onto one scene attribute."""
    if "x" in props or "y" in props:
        try:
            cur_x, cur_y = float(getattr(inst, "x", props.get("x", 0.0))), float(getattr(inst, "y", props.get("y", 0.0)))
            layout.update_item_geometry(
                attr_name, float(props.get("x", cur_x)), float(props.get("y", cur_y)),
                float(props["w"]) if "w" in props else None,
                float(props["h"]) if "h" in props else None, record=False,
            )
        except (TypeError, ValueError):
            pass
    for pk, pv in props.items():
        if pk not in ("x", "y", "w", "h", "keyframes", "ease"):
            layout.update_property(attr_name, pk, pv, record=False)


def apply_layout_to_scene(layout: Any, frame: Optional[int], eval_fn: Callable[[str, int], Dict[str, Any]]) -> None:
    """Applies loaded layout overrides and keyframe tracks to discovered scene objects."""
    layout.auto_discover_scene_elements()
    if not layout.scene or not layout.data:
        return
    if not getattr(layout.scene, "_is_worker_chunk", False) and not getattr(layout, "_applied_announced", False):
        base_name = os.path.basename(layout.filepath) if layout.filepath else "layout.json"
        kf_count = sum(len(layout.get_keyframes(k)) for k in layout.data if isinstance(layout.data[k], dict))
        print(f"[*] Applied companion layout: {base_name} ({len(layout.data)} objects configured{f', {kf_count} animated keyframes' if kf_count > 0 else ''})")
        layout._applied_announced = True

    is_anim = frame is not None and layout.has_active_keyframes
    for attr_name, props_raw in layout.data.items():
        if not isinstance(props_raw, dict):
            continue
        item = layout.registered_items.get(attr_name)
        inst = item.get("instance") or item.get("target") or item.get("obj") or item.get("mobject") if item else getattr(layout.scene, attr_name, None)
        if inst is None or (is_anim and not layout.has_keyframes(attr_name)):
            continue
        props = eval_fn(attr_name, frame) if (is_anim and frame is not None) else props_raw
        apply_single_object_props(layout, attr_name, inst, props)
