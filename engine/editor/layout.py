"""Resolution-independent interactive layout manager and keyframe engine for GameScene."""

import copy
import inspect
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from engine.core.rect import Rect, ScreenPoint
from engine.editor._layout_character import (
    extract_character_default_props,
    sync_character_property,
)
from engine.editor._layout_discovery import (
    apply_item_geometry,
    apply_property_to_instance,
    coerce_int_prop_if_needed,
    discover_scene_items,
)
from engine.editor._layout_keyframes import (
    add_layout_keyframe,
    apply_layout_to_scene,
    evaluate_keyframes_at_frame,
    normalize_keyframes,
    remove_layout_keyframe,
)
from engine.editor._layout_presets import (
    ASSET_PRESETS,
    EASING_MAP,
    ease_in_cubic,
    ease_in_out_cubic,
    ease_in_out_quad,
    ease_in_quad,
    ease_linear,
    ease_out_cubic,
    ease_out_quad,
    ease_smoothstep,
    interpolate_value,
)
from engine.utils.opts import expose_opts_signature, extract_opts, mirror_opts_signature

__all__ = [
    "ease_linear",
    "ease_in_quad",
    "ease_out_quad",
    "ease_in_out_quad",
    "ease_in_cubic",
    "ease_out_cubic",
    "ease_in_out_cubic",
    "ease_smoothstep",
    "EASING_MAP",
    "interpolate_value",
    "ASSET_PRESETS",
    "SceneLayout",
]

_POS_OPTS: Dict[str, Any] = {
    "size": None, "offset": (0.0, 0.0), "anchor": "center", "space": "screen",
    "scale": None, "label": None, "camera": None, "properties": None,
    "asset_type": None, "func": None, "scaled": True,
}

_ASSET_OPTS: Dict[str, Any] = {
    "size": None, "offset": None, "asset_type": None, "default_scale": 1.0,
    "anchor": None, "space": "screen", "label": None, "camera": None,
    "properties": None, "func": None,
}

_CHAR_OPTS: Dict[str, Any] = {
    "scale_factor": None, "space": "world", "label": None, "camera": None, "properties": None,
}


class SceneLayout:
    """Manages resolution-independent layout, live tuning, and keyframes for GameScene."""

    def __init__(self, scene=None, filepath: Optional[str] = None):
        """Initializes layout state, undo stacks, and loads companion JSON overrides."""
        self.scene = scene
        self.filepath = filepath or self._auto_discover_filepath()
        self.data: Dict[str, Any] = {}
        self.registered_items: Dict[str, Dict[str, Any]] = {}
        self.dirty = False
        self.history: List[Dict[str, Any]] = []
        self.future: List[Dict[str, Any]] = []
        self.max_history = 50
        self.load()

    def push_history(self):
        """Pushes current layout state snapshot to the undo history stack."""
        self.history.append(copy.deepcopy(self.data))
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self.future.clear()

    def undo(self, current_frame: Optional[int] = None) -> bool:
        """Rolls back layout to previous history snapshot."""
        if not self.history:
            return False
        self.future.append(copy.deepcopy(self.data))
        self.data = self.history.pop()
        self.dirty = True
        self.apply(current_frame)
        return True

    def redo(self, current_frame: Optional[int] = None) -> bool:
        """Re-applies previously undone layout state."""
        if not self.future:
            return False
        self.history.append(copy.deepcopy(self.data))
        self.data = self.future.pop()
        self.dirty = True
        self.apply(current_frame)
        return True

    @property
    def can_undo(self) -> bool:
        """Returns True if undo history stack is non-empty."""
        return len(self.history) > 0

    @property
    def can_redo(self) -> bool:
        """Returns True if redo stack is non-empty."""
        return len(self.future) > 0

    def clear_registered(self):
        """Clears registered items for the current frame."""
        self.registered_items.clear()

    def auto_discover_scene_elements(self):
        """Auto-discovers interactive objects on self.scene for visual editing."""
        discover_scene_items(self.scene, self.data, self.registered_items, self._get_scale())

    def _auto_discover_filepath(self) -> str:
        """Finds companion layout JSON path from scene source file or CLI script."""
        script_path = None
        if self.scene:
            try:
                script_path = inspect.getfile(self.scene.__class__)
            except (TypeError, OSError):
                pass
        if not script_path and sys.argv and sys.argv[0]:
            script_path = os.path.abspath(sys.argv[0])
        if script_path and os.path.exists(script_path):
            return f"{os.path.splitext(script_path)[0]}_layout.json"
        return os.path.abspath("scene_layout.json")

    def load(self) -> bool:
        """Loads layout data from JSON file if it exists."""
        if not (self.filepath and os.path.isfile(self.filepath)):
            return False
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            self.dirty = False
            return True
        except (OSError, json.JSONDecodeError, ValueError) as e:
            print(f"[SceneLayout] Warning: Failed to load {self.filepath}: {e}")
            return False

    def save(self) -> bool:
        """Saves current layout data to JSON file."""
        if not self.filepath:
            return False
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.filepath)), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            self.dirty = False
            print(f"[SceneLayout] Saved {len(self.data)} layout items to {self.filepath}")
            return True
        except (OSError, TypeError, ValueError) as e:
            print(f"[SceneLayout] Error saving to {self.filepath}: {e}")
            return False

    def _get_scale(self, scale: Optional[float] = None) -> float:
        """Returns explicit override scale or scene resolution scaling multiplier."""
        if scale is not None:
            return scale
        if self.scene and hasattr(self.scene, "scale"):
            return float(self.scene.scale)
        return 1.0

    def _get_viewport_offset(self, scale: Optional[float] = None) -> Tuple[float, float]:
        """Returns scene viewport centering offset (x, y) in physical pixels."""
        if scale is None and self.scene and hasattr(self.scene, "viewport_offset"):
            return tuple(self.scene.viewport_offset)
        return (0.0, 0.0)

    def rect(
        self,
        name: str,
        default: Tuple[float, float, float, float] = (0, 0, 100, 100),
        scale: Optional[float] = None,
        label: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
        func: Optional[Any] = None,
        scaled: bool = True,
    ) -> Rect:
        """Retrieves or registers a Rect element (screen pixels when scaled=True)."""
        sc = self._get_scale(scale)
        vx, vy = self._get_viewport_offset(scale)
        if name not in self.data or not isinstance(self.data[name], dict):
            item_data = {"x": float(default[0]), "y": float(default[1]), "w": float(default[2]), "h": float(default[3])}
            if properties:
                item_data.update(properties)
            self.data[name] = item_data
        elif properties:
            for pk, pv in properties.items():
                if pk not in self.data[name] or self.data[name][pk] is None:
                    self.data[name][pk] = list(pv) if isinstance(pv, (list, tuple)) else pv

        entry = self.data[name]
        rx, ry = float(entry.get("x", default[0])), float(entry.get("y", default[1]))
        rw, rh = float(entry.get("w", default[2])), float(entry.get("h", default[3]))
        scaled_rect = Rect(int(round(vx + rx * sc)), int(round(vy + ry * sc)), int(round(rw * sc)), int(round(rh * sc)))
        self.registered_items[name] = {
            "name": name, "label": label or name, "type": "rect",
            "asset_type": "blackboard" if "blackboard" in name.lower() else "rect",
            "func": func, "logical_x": rx, "logical_y": ry, "logical_w": rw, "logical_h": rh,
            "screen_rect": scaled_rect,
            "properties": {k: v for k, v in entry.items() if k not in ("x", "y", "w", "h")},
        }
        return scaled_rect if scaled else Rect(rx, ry, rw, rh)

    def logical_rect(
        self, name: str, default: Tuple[float, float, float, float] = (0, 0, 100, 100),
        label: Optional[str] = None, properties: Optional[Dict[str, Any]] = None, func: Optional[Any] = None,
    ) -> Rect:
        """Retrieves unscaled logical Rect(x, y, w, h) in 1080p coordinates."""
        return self.rect(name, default=default, label=label, properties=properties, func=func, scaled=False)

    def _project_pos_screen_rect(
        self, rx: float, ry: float, w_log: float, h_log: float, o: Dict[str, Any], sc: float
    ) -> Tuple[float, float, Any, Rect]:
        """Projects logical point and size onto screen pixels and bounding Rect."""
        item_scale = float(self.data[o["_name"]].get("scale", 1.0)) if o.get("_name") in self.data else 1.0
        off_x, off_y = float(o["offset"][0]) * item_scale, float(o["offset"][1]) * item_scale
        cam, space = o["camera"], o["space"]
        if cam is None and space == "world" and self.scene:
            cam = getattr(self.scene, "camera", None)
        if space == "world" and cam and hasattr(cam, "transform"):
            sx, sy = cam.transform(rx, ry)
            cx_px, cy_px = cam.transform(rx + off_x, ry + off_y)
            w_px, h_px, mult = w_log * cam.zoom, h_log * cam.zoom, cam.zoom
        else:
            vx, vy = self._get_viewport_offset(o["scale"])
            sx, sy = vx + rx * sc, vy + ry * sc
            cx_px, cy_px = vx + (rx + off_x) * sc, vy + (ry + off_y) * sc
            w_px, h_px, mult = w_log * sc, h_log * sc, sc
        left_px, top_px = ((cx_px - w_px * 0.5, cy_px - h_px * 0.5) if o["anchor"] == "center" else (sx + off_x * mult, sy + off_y * mult))
        return sx, sy, cam, Rect(int(round(left_px)), int(round(top_px)), max(10, int(round(w_px))), max(10, int(round(h_px))))

    def pos(self, name: str, default: Tuple[float, float] = (0, 0), **opts: Any) -> Tuple[float, float]:
        """Retrieves or registers a coordinate tuple (screen pixels or logical)."""
        o = extract_opts(opts, _POS_OPTS, "SceneLayout.pos")
        sc = self._get_scale(o["scale"])
        props = o["properties"]
        if name not in self.data or not isinstance(self.data[name], dict):
            item_data = {"x": float(default[0]), "y": float(default[1])}
            if props:
                item_data.update(props)
            self.data[name] = item_data
        elif props:
            for pk, pv in props.items():
                if pk not in self.data[name] or self.data[name][pk] is None:
                    self.data[name][pk] = list(pv) if isinstance(pv, (list, tuple)) else pv

        entry = self.data[name]
        rx, ry = float(entry.get("x", default[0])), float(entry.get("y", default[1]))
        item_scale = float(entry.get("scale", 1.0))
        size = o["size"]
        if size is not None:
            base_w, base_h = float(size[0]), float(size[1])
            w_log, h_log = base_w * item_scale, base_h * item_scale
        else:
            base_w = base_h = float(entry.get("radius", 20.0)) * item_scale * 2.0
            w_log, h_log = base_w, base_h

        o["_name"] = name
        sx, sy, cam, screen_rect = self._project_pos_screen_rect(rx, ry, w_log, h_log, o, sc)
        self.registered_items[name] = {
            "name": name, "label": o["label"] or name, "type": "asset" if size else "point",
            "asset_type": o["asset_type"], "func": o["func"], "anchor": o["anchor"], "space": o["space"],
            "logical_x": rx, "logical_y": ry, "logical_w": w_log, "logical_h": h_log,
            "base_w": base_w, "base_h": base_h,
            "offset": (float(o["offset"][0]), float(o["offset"][1])),
            "screen_rect": screen_rect, "camera": cam,
            "properties": {k: v for k, v in entry.items() if k not in ("x", "y")},
        }
        return ScreenPoint(int(round(sx)), int(round(sy))) if o["scaled"] else (rx, ry)

    def logical_pos(self, name: str, default: Tuple[float, float] = (0, 0), **kwargs) -> Tuple[float, float]:
        """Retrieves unscaled logical (x, y) in 1080p canvas coordinates."""
        kwargs["scaled"] = False
        return self.pos(name, default=default, **kwargs)

    def asset(self, name: str, default: Tuple[float, float] = (0, 0), **opts: Any) -> Tuple[int, int]:
        """Registers an asset with preset-resolved bounding geometry and visual offset."""
        o = extract_opts(opts, _ASSET_OPTS, "SceneLayout.asset")
        asset_type = o["asset_type"]
        preset = ASSET_PRESETS.get(asset_type) if asset_type else next(
            (p for k, p in ASSET_PRESETS.items() if k in name.lower()), None
        )
        size = o["size"] or (preset["size"] if preset else (100.0, 100.0))
        offset = o["offset"] if o["offset"] is not None else (preset["offset"] if preset else (0.0, 0.0))
        anchor = o["anchor"] or (preset.get("anchor", "center") if preset else "center")
        props = o["properties"].copy() if o["properties"] else {}
        props.setdefault("scale", o["default_scale"])
        return self.pos(
            name=name, default=default, size=size, offset=offset, anchor=anchor,
            space=o["space"], label=o["label"] or name, camera=o["camera"],
            properties=props, asset_type=asset_type, func=o["func"],
        )

    def _compute_character_box(
        self, char_obj: Any, sf: float, init_pos: Tuple[float, float], space: str
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Computes character bounding dimensions and visual center offset."""
        if char_obj is not None and hasattr(char_obj, "get_bounding_box"):
            bx, by, bw, bh = char_obj.get_bounding_box()
            sc = self._get_scale()
            if space == "screen" and sc > 0:
                safe_sc = max(1e-6, float(sc))
                return (bw / safe_sc, bh / safe_sc), ((bx + bw * 0.5) / safe_sc - init_pos[0], (by + bh * 0.5) / safe_sc - init_pos[1])
            return (bw, bh), (bx + bw * 0.5 - init_pos[0], by + bh * 0.5 - init_pos[1])
        return (1.15 * sf, 2.45 * sf), (0.0, 0.10 * sf)

    def character(
        self, name: str, char_obj: Optional[Any] = None, default: Tuple[float, float] = (0, 0), **opts: Any
    ) -> Tuple[int, int]:
        """Registers a PuppetCharacter with layout coordinates and inspector properties."""
        o = extract_opts(opts, _CHAR_OPTS, "SceneLayout.character")
        sf = o["scale_factor"] if o["scale_factor"] is not None else (getattr(char_obj, "scale_factor", 100.0) if char_obj is not None else 100.0)
        init_pos = default
        if init_pos == (0, 0) and char_obj is not None:
            ox, oy = getattr(char_obj, "x", 0.0), getattr(char_obj, "y", 0.0)
            if ox != 0.0 or oy != 0.0:
                safe_sc = max(1e-6, self._get_scale())
                init_pos = (ox, oy) if o["space"] == "world" else (ox / safe_sc, oy / safe_sc)

        char_size, char_offset = self._compute_character_box(char_obj, sf, init_pos, o["space"])
        props = extract_character_default_props(char_obj, sf)
        if o["properties"]:
            props.update(o["properties"])

        coords = self.pos(
            name=name, default=init_pos, size=char_size, offset=char_offset, anchor="center",
            space=o["space"], label=o["label"] or f"Character: {name}",
            camera=o["camera"], properties=props, asset_type="character",
        )
        if char_obj is not None and name in self.registered_items:
            self._sync_registered_character(name, char_obj, init_pos, o["space"])
        return coords

    def _sync_registered_character(self, name: str, char_obj: Any, init_pos: Tuple[float, float], space: str) -> None:
        """Applies stored coordinates, property overrides, and idle animation to char_obj."""
        self.registered_items[name]["instance"] = char_obj
        entry = self.data.get(name, {})
        rx, ry = float(entry.get("x", init_pos[0])), float(entry.get("y", init_pos[1]))
        sc = self._get_scale()
        char_obj.x = rx if space == "world" else rx * sc
        char_obj.y = ry if space == "world" else ry * sc
        for p_k, p_v in entry.items():
            if p_k not in ("x", "y", "w", "h"):
                sync_character_property(char_obj, p_k, p_v, self.registered_items[name])
        if getattr(char_obj, "idle_breathing", False) and hasattr(char_obj, "animate_idle"):
            curr_frame = getattr(self.scene, "current_frame", getattr(self.scene, "frame", 0))
            fps_val = float(getattr(self.scene, "fps", 30))
            char_obj.animate_idle((curr_frame / max(1.0, fps_val)) * float(getattr(char_obj, "idle_speed", 1.0)))
        if hasattr(char_obj, "update_pose"):
            char_obj.update_pose()

    def val(
        self, name: str, prop: Optional[str] = None, default: Any = 0.0,
        scaled: bool = False, scale: Optional[float] = None,
    ) -> Any:
        """Retrieves a number, boolean, or color tuple from layout data."""
        sc = self._get_scale(scale) if scaled else 1.0
        stored_default = list(default) if isinstance(default, (list, tuple)) else default
        if prop:
            if name not in self.data or not isinstance(self.data[name], dict):
                self.data[name] = {}
            if prop not in self.data[name] and default is not None:
                self.data[name][prop] = stored_default
            raw = self.data[name].get(prop, default)
        else:
            if name not in self.data and default is not None:
                self.data[name] = stored_default
            raw = self.data.get(name, default)
        if isinstance(raw, (list, tuple)):
            return tuple(raw)
        if isinstance(raw, bool):
            return bool(raw)
        if isinstance(raw, (int, float)):
            return raw * sc if scaled else raw
        return raw

    def update_item_geometry(
        self, name: str, logical_x: float, logical_y: float,
        logical_w: Optional[float] = None, logical_h: Optional[float] = None, record: bool = True,
    ):
        """Updates stored logical coordinates and live instance transform."""
        dx = dy = 0.0
        if record:
            if name not in self.data:
                self.data[name] = {}
            old_x = float(self.data[name].get("x", logical_x)) if isinstance(self.data[name], dict) else float(logical_x)
            old_y = float(self.data[name].get("y", logical_y)) if isinstance(self.data[name], dict) else float(logical_y)
            dx, dy = float(logical_x) - old_x, float(logical_y) - old_y
            target_d = self.data[name] if isinstance(self.data[name], dict) else {}
            target_d["x"], target_d["y"] = round(float(logical_x), 1), round(float(logical_y), 1)
            if logical_w is not None:
                target_d["w"] = round(float(logical_w), 1)
            if logical_h is not None:
                target_d["h"] = round(float(logical_h), 1)
            self.data[name] = target_d
            self.dirty = True
        if name in self.registered_items:
            apply_item_geometry(self.registered_items[name], logical_x, logical_y, dx, dy, record, self._get_scale())

    def update_property(self, name: str, prop: str, value: Any, record: bool = True):
        """Updates a custom parameter on a registered scene element and layout store."""
        if record and (name not in self.data or not isinstance(self.data[name], dict)):
            self.data[name] = {}
        item = self.registered_items.get(name) if hasattr(self, "registered_items") else None
        inst = item.get("instance") or item.get("target") or item.get("obj") or item.get("mobject") if item else None
        value = coerce_int_prop_if_needed(prop, inst, value)
        if record:
            self.data[name][prop] = value
            self.dirty = True
        if item is None:
            return
        if "properties" in item and isinstance(item["properties"], dict):
            item["properties"][prop] = value
        if inst is not None:
            apply_property_to_instance(inst, prop, value, item, sync_character_property)

    @property
    def has_active_keyframes(self) -> bool:
        """Returns True if any scene element has keyframe animation tracks."""
        return any(isinstance(v, dict) and v.get("keyframes") for v in (self.data or {}).values())

    def get_keyframes(self, item_name: str) -> List[Dict[str, Any]]:
        """Returns sorted list of keyframes for item_name."""
        return normalize_keyframes((self.data or {}).get(item_name))

    def get_keyframe_frames(self, item_name: str) -> List[int]:
        """Returns sorted keyframe indices for item_name."""
        return [kf["frame"] for kf in self.get_keyframes(item_name)]

    def has_keyframes(self, item_name: Optional[str] = None) -> bool:
        """Checks whether an item or the scene has any keyframes."""
        return len(self.get_keyframes(item_name)) > 0 if item_name is not None else self.has_active_keyframes

    def add_keyframe(self, item_name: str, frame: int, properties: Optional[Dict[str, Any]] = None, ease: str = "easeInOutQuad") -> Dict[str, Any]:
        """Adds or updates a keyframe snapshot for item_name at frame."""
        return add_layout_keyframe(self, item_name, frame, properties, ease)

    def remove_keyframe(self, item_name: str, frame: int) -> bool:
        """Removes a keyframe at the given frame for item_name."""
        return remove_layout_keyframe(self, item_name, frame)

    def evaluate_item_keyframes(self, item_name: str, frame: int) -> Dict[str, Any]:
        """Evaluates eased property dictionary for item_name at frame."""
        base = self.data.get(item_name, {}) if isinstance(self.data.get(item_name), dict) else {}
        return evaluate_keyframes_at_frame(self.get_keyframes(item_name), base, frame)

    def apply(self, frame: Optional[int] = None):
        """Applies loaded layout overrides and keyframe tracks to discovered scene objects."""
        apply_layout_to_scene(self, frame, self.evaluate_item_keyframes)

    def _sync_character_property(self, inst: Any, prop: str, value: Any, item: Dict[str, Any]):
        """Synchronizes interactive property adjustment onto a PuppetCharacter instance."""
        sync_character_property(inst, prop, value, item)


expose_opts_signature(SceneLayout.pos, _POS_OPTS)
mirror_opts_signature(SceneLayout.logical_pos, SceneLayout.pos)
expose_opts_signature(SceneLayout.asset, _ASSET_OPTS)
expose_opts_signature(SceneLayout.character, _CHAR_OPTS)
