"""
Procedural clothing and apparel renderers (suit, dress shirt, hoodie, tank top, t-shirt, neckwear).
Facade dispatching garment style builders and re-exporting neckwear helpers.
"""

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
import skia

from engine.core.surface import Surface
from ._clothing_casual import (
    _draw_hoodie_torso,
    _draw_standalone_neckwear,
    _draw_tank_top_torso,
    _draw_tshirt_torso,
)
from ._clothing_neckwear import (
    _draw_bowtie,
    _draw_hoodie_grommet_and_aglet,
    _draw_rounded_neck_collar,
    _draw_shirt_button,
    _make_ribbon_polygon,
)
from ._clothing_shirts import _draw_dress_shirt_torso, _draw_suit_torso
from ._prim_torso import get_neck_specs, get_torso_path
from .registry import CharacterLayerContext, draw_registered_layers
from .types import BodyType, ShirtStyle


@lru_cache(maxsize=32)
def _load_logo_asset(logo_path: str) -> Tuple[str, Any]:
    """Loads and caches a PNG/WebP/JPG Skia Image or SVGDOM for chest logo rendering."""
    p = Path(logo_path)
    if not p.is_file():
        repo_root = Path(__file__).resolve().parent.parent.parent
        candidate = repo_root / logo_path
        if candidate.is_file():
            p = candidate
        else:
            return ("none", None)
    try:
        data = p.read_bytes()
        if p.suffix.lower() == ".svg":
            dom = skia.SVGDOM.MakeFromStream(skia.MemoryStream(data))
            return ("svg", dom) if dom is not None else ("none", None)
        img = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(data))
        return ("img", img) if img is not None else ("none", None)
    except (OSError, RuntimeError, TypeError, ValueError):
        return ("none", None)


def _draw_chest_logo(canvas: Optional[skia.Canvas], params: Dict[str, Any]) -> None:
    """Draws an optional client logo badge onto the upper-left chest area."""
    if canvas is None or params.get("is_back"):
        return
    cfg = params.get("cfg")
    logo_path = getattr(cfg, "chest_logo_path", None) if cfg is not None else None
    if not logo_path:
        return
    kind, asset = _load_logo_asset(str(logo_path))
    if asset is None:
        return

    tw, th = float(params["tw"]), float(params["th"])
    itx, top_y = float(params["itx"]), float(params["top_y"])
    logo_scale = max(0.1, float(getattr(cfg, "chest_logo_scale", 1.0)))
    off_x, off_y = getattr(cfg, "chest_logo_offset", (0.0, 0.0))

    target_w = tw * 0.22 * logo_scale
    cx = itx + tw * (0.20 + float(off_x))
    cy = top_y + th * (0.24 + float(off_y))

    canvas.save()
    if kind == "svg":
        csize = asset.containerSize()
        ow = csize.width() if csize.width() > 0 else 100.0
        oh = csize.height() if csize.height() > 0 else 100.0
        target_h = target_w * (oh / ow)
        asset.setContainerSize(skia.Size(ow, oh))
        canvas.translate(cx - target_w * 0.5, cy - target_h * 0.5)
        canvas.scale(target_w / ow, target_h / oh)
        asset.render(canvas)
    elif kind == "img":
        ow = max(1.0, float(asset.width()))
        oh = max(1.0, float(asset.height()))
        target_h = target_w * (oh / ow)
        dst = skia.Rect.MakeXYWH(cx - target_w * 0.5, cy - target_h * 0.5, target_w, target_h)
        canvas.drawImageRect(asset, dst, skia.SamplingOptions(skia.FilterMode.kLinear))
    canvas.restore()


_STYLE_DRAWERS: Dict[ShirtStyle, Callable[[Surface, Optional[skia.Canvas], Dict[str, Any]], None]] = {
    ShirtStyle.SUIT: _draw_suit_torso,
    ShirtStyle.DRESS_SHIRT: _draw_dress_shirt_torso,
    ShirtStyle.HOODIE: _draw_hoodie_torso,
    ShirtStyle.T_SHIRT: _draw_tshirt_torso,
    ShirtStyle.TANK_TOP: _draw_tank_top_torso,
}


def _draw_shirt_and_neckwear(
    surface: Surface, cx: float, cy: float, torso_w: float, torso_h: float,
    sc: float, config: Any, opacity: int = 255, body_yaw: float = 0.0,
    sh_lift_l: float = 0.0, sh_lift_r: float = 0.0,
    spine_bend: float = 0.0, pelvis_tilt: float = 0.0,
    is_3d_atlas: bool = False,
    is_back: bool = False,
) -> None:
    """Dispatches tailored upper-body garment and neckwear rendering with 2.5D yaw parallax."""
    if not config:
        return
    yaw = max(-1.0, min(1.0, float(body_yaw)))
    eff_tw = torso_w * math.cos(yaw * 0.42)
    tw, th = int(round(eff_tw * sc)), int(round(torso_h * sc))
    if tw <= 0 or th <= 0:
        return

    style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    r, g, b = getattr(config, "shirt_color", (50, 100, 200))[:3]
    cid = getattr(config, "character_id", "")
    body = getattr(config, "body_type", BodyType.AVERAGE)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {}
    sf_est = (torso_w * sc) / (0.58 * bp.get("torso_w", 1.0))

    placket_shift = yaw * tw * 0.10
    itx, ity = int(round(cx + placket_shift)), int(round(cy))
    top_y, bot_y = int(math.floor(cy - torso_h * sc * 0.5)), int(math.ceil(cy + torso_h * sc * 0.5))
    canvas = getattr(surface, "canvas", None)
    needs_alpha = opacity < 255 and canvas is not None
    if needs_alpha:
        canvas.saveLayerAlpha(skia.Rect(float(itx - tw * 2.5), float(top_y - th * 0.5), float(itx + tw * 2.5), float(bot_y + th * 1.5)), int(opacity))

    _, _, neck_cur_w, _, _ = get_neck_specs(sf_est, config)
    c_br = int(5.5 * sf_est / 100)
    torso_path = get_torso_path(
        float(round(cx)), float(ity), float(tw), float(th), float(c_br), config,
        sh_lift_l=sh_lift_l, sh_lift_r=sh_lift_r,
        spine_bend=spine_bend, pelvis_tilt=pelvis_tilt,
    )
    clipped_yaw = abs(yaw) > 1e-3 and canvas is not None
    if clipped_yaw:
        canvas.save()
        canvas.clipPath(torso_path, doAntiAlias=True)

    params = {
        "cx": cx + placket_shift, "cy": cy, "torso_w": eff_tw, "torso_h": torso_h, "sc": sc,
        "tw": tw, "th": th, "itx": itx, "ity": ity, "top_y": top_y, "bot_y": bot_y,
        "r": r, "g": g, "b": b, "cfg": config, "cid": cid, "body": body,
        "style": style, "sf_est": sf_est, "c_br": c_br, "neck_cur_w": neck_cur_w,
        "torso_path": torso_path,
        "is_3d_atlas": bool(is_3d_atlas),
        "is_back": bool(is_back),
        "is_necktie": bool(getattr(config, "tie", False)),
        "is_bowtie": bool(getattr(config, "bowtie", False)),
        "tie_col": getattr(config, "tie_color", (180, 30, 30)),
    }
    drawer = _STYLE_DRAWERS.get(style)
    if drawer is not None and ((not is_back) or style == ShirtStyle.HOODIE):
        drawer(surface, canvas, params)
    if not is_back:
        if clipped_yaw and params["is_bowtie"]:
            canvas.restore()
            _draw_standalone_neckwear(surface, params)
            canvas.save()
            canvas.clipPath(torso_path, doAntiAlias=True)
        else:
            _draw_standalone_neckwear(surface, params)
        _draw_chest_logo(canvas, params)

    custom_torso = getattr(config, "custom_torso_layers", ()) or ()
    if custom_torso:
        ctx = CharacterLayerContext(
            surface=surface,
            canvas=canvas,
            cx=float(params["cx"]),
            cy=float(cy),
            width=float(eff_tw),
            height=float(torso_h),
            sc=float(sc),
            config=config,
            opacity=int(opacity),
            yaw=float(yaw),
            is_back=bool(is_back),
            is_3d_atlas=bool(is_3d_atlas),
        )
        draw_registered_layers(tuple(custom_torso), ctx)

    if clipped_yaw:
        canvas.restore()
    if needs_alpha and canvas is not None:
        canvas.restore()


def _get_shirt_mods(style: ShirtStyle) -> dict:
    """Returns garment capability flags for the given `ShirtStyle`."""
    base = {"collar": False, "v_neck": False, "sleeveless": False, "lapel": False, "hood": False, "overlay_color": None}
    if style == ShirtStyle.DRESS_SHIRT:
        base["collar"] = True
    elif style == ShirtStyle.HOODIE:
        base["hood"] = True
    elif style == ShirtStyle.TANK_TOP:
        base["sleeveless"] = True
    elif style == ShirtStyle.SUIT:
        base["collar"] = True
        base["lapel"] = True
    return base


__all__ = [
    "_draw_bowtie",
    "_draw_hoodie_grommet_and_aglet",
    "_draw_rounded_neck_collar",
    "_draw_shirt_and_neckwear",
    "_draw_shirt_button",
    "_get_shirt_mods",
    "_make_ribbon_polygon",
]
