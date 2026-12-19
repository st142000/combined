"""
Procedural clothing and apparel renderers (suit, dress shirt, hoodie, tank top, t-shirt, neckwear).
Facade dispatching garment style builders and re-exporting neckwear helpers.
"""

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
import skia

from engine.core.surface import Surface, _parse_color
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
from ._opts import clamp_u8, shade_rgb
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


def _eval_quad_pt(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], t: float) -> Tuple[float, float]:
    u = 1.0 - t
    return (u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1])


def _draw_compositional_inner_top(canvas: Optional[skia.Canvas], params: Dict[str, Any]) -> None:
    """Renders compositional inner-top necklines (`vneck`, `lace_vneck`, `scoop`, `crew`, `turtleneck`) and patterns."""
    if canvas is None or params.get("is_back"):
        return
    cfg = params.get("cfg")
    if cfg is None:
        return
    neckline = str(getattr(cfg, "inner_top_neckline", "auto") or "auto").strip().lower()
    pattern = str(getattr(cfg, "inner_top_pattern", "solid") or "solid").strip().lower()
    is_open = cfg.is_open_blazer() if hasattr(cfg, "is_open_blazer") else bool(getattr(cfg, "open_suit_front", False))
    if neckline == "auto" and pattern == "solid":
        return

    itx = float(params["itx"])
    tw, th = float(params["tw"]), float(params["th"])
    top_y = float(params["top_y"])
    neck_cur_w = float(params["neck_cur_w"])
    is_3d = bool(params.get("is_3d_atlas"))

    raw_ic = getattr(cfg, "inner_top_color", None)
    top_rgb = (
        (clamp_u8(raw_ic[0]), clamp_u8(raw_ic[1]), clamp_u8(raw_ic[2]))
        if raw_ic is not None
        else (tuple(int(c) for c in cfg.shirt_color[:3]) if not is_open else (124, 42, 146))
    )
    top_hi = (min(255, int(top_rgb[0] * 1.24 + 14)), min(255, int(top_rgb[1] * 1.24 + 14)), min(255, int(top_rgb[2] * 1.24 + 14)))
    top_deep = shade_rgb(top_rgb, 0.62)
    top_trim = (min(255, int(top_rgb[0] * 1.32 + 22)), min(255, int(top_rgb[1] * 1.32 + 22)), min(255, int(top_rgb[2] * 1.32 + 22)))

    skin_neck = cfg.get_neck_color() if hasattr(cfg, "get_neck_color") else (228, 190, 154)
    skin_lit = cfg.get_skin() if hasattr(cfg, "get_skin") else (244, 212, 188)

    if is_open and neckline in ("vneck", "lace_vneck", "scoop", "crew", "turtleneck", "auto"):
        # Clip cleanly inside the blazer/jacket V-opening (generalizes Flávia's open-blazer inner top!)
        v_h = th * 0.48
        button_y = top_y + v_h
        gorge_w = max(5.0, neck_cur_w * 0.62)
        top_pad = max(2.0, th * 0.025) if is_3d else 0.0
        seam_over = max(top_pad, max(3.2, th * 0.028))
        v_top = top_y - seam_over
        y_cover = top_y - max(0.6, th * 0.005)
        top_w = gorge_w * 0.92
        v_path = skia.Path()
        v_path.moveTo(itx - top_w, v_top)
        v_path.lineTo(itx + top_w, v_top)
        v_path.lineTo(itx + gorge_w, y_cover)
        v_path.lineTo(itx, button_y - th * 0.002)
        v_path.lineTo(itx - gorge_w, y_cover)
        v_path.close()

        canvas.save()
        canvas.clipPath(v_path, doAntiAlias=True)

        if neckline == "turtleneck":
            tn_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(itx, v_top), skia.Point(itx, button_y)],
                colors=[_parse_color(top_hi), _parse_color(top_rgb), _parse_color(top_deep)],
                positions=[0.0, 0.45, 1.0],
            )
            canvas.drawPath(v_path, skia.Paint(Shader=tn_grad, AntiAlias=True))
            canvas.restore()
            return

        # Skin decollete underpaint feathered smoothly into PuppetNeck
        grad_end = top_y + v_h * 0.58
        t_solid = max(0.02, min(0.18, (y_cover - v_top) / max(1.0, grad_end - v_top)))
        skin_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(itx, v_top), skia.Point(itx, grad_end)],
            colors=[
                _parse_color((*skin_neck, 0)),
                _parse_color((*skin_neck, 132)),
                _parse_color((*skin_neck, 255)),
                _parse_color((*skin_lit, 255)),
            ],
            positions=[0.0, t_solid * 0.5, t_solid, 1.0],
        )
        canvas.drawPath(v_path, skia.Paint(Shader=skin_grad, AntiAlias=True))

        # Inner garment neckline path
        neck_top_y = top_y + th * (0.048 if neckline == "crew" else 0.068)
        neck_dip_y = top_y + th * (0.105 if neckline == "crew" else (0.155 if neckline == "scoop" else 0.198))
        is_lace = (neckline == "lace_vneck" or pattern == "subtle_lace")
        p_l0 = (itx - gorge_w * 1.12, neck_top_y)
        p_r0 = (itx + gorge_w * 1.12, neck_top_y)

        top_path = skia.Path()
        rim_path = skia.Path()
        if is_lace:
            # Refined scalloped V-neck lace spline (generalized from Flávia's studio lace V-neck)
            p_l1 = (itx - gorge_w * 0.42, neck_dip_y - th * 0.016)
            p_apex = (itx, neck_dip_y)
            p_r1 = (itx + gorge_w * 0.42, neck_dip_y - th * 0.016)
            n_side = 5
            pts_v = [_eval_quad_pt(p_l0, p_l1, p_apex, k / float(n_side)) for k in range(n_side)]
            pts_v.extend(_eval_quad_pt(p_apex, p_r1, p_r0, k / float(n_side)) for k in range(n_side + 1))
            top_path.moveTo(*pts_v[0])
            rim_path.moveTo(*pts_v[0])
            for k in range(len(pts_v) - 1):
                pa, pb = pts_v[k], pts_v[k + 1]
                dx, dy = pb[0] - pa[0], pb[1] - pa[1]
                seg_l = math.hypot(dx, dy)
                if seg_l > 1e-4:
                    nx, ny = dy / seg_l, -dx / seg_l
                    if ny > 0.0:
                        nx, ny = -nx, -ny
                    ctrl = (0.5 * (pa[0] + pb[0]) + nx * seg_l * 0.50, 0.5 * (pa[1] + pb[1]) + ny * seg_l * 0.50)
                    top_path.quadTo(float(ctrl[0]), float(ctrl[1]), float(pb[0]), float(pb[1]))
                    rim_path.quadTo(float(ctrl[0]), float(ctrl[1]), float(pb[0]), float(pb[1]))
                else:
                    top_path.lineTo(float(pb[0]), float(pb[1]))
                    rim_path.lineTo(float(pb[0]), float(pb[1]))
        elif neckline in ("scoop", "crew"):
            top_path.moveTo(*p_l0)
            top_path.quadTo(float(itx), float(neck_dip_y + th * 0.03), *p_r0)
            rim_path.moveTo(*p_l0)
            rim_path.quadTo(float(itx), float(neck_dip_y + th * 0.03), *p_r0)
        else:
            top_path.moveTo(*p_l0)
            top_path.lineTo(float(itx), float(neck_dip_y))
            top_path.lineTo(*p_r0)
            rim_path.moveTo(*p_l0)
            rim_path.lineTo(float(itx), float(neck_dip_y))
            rim_path.lineTo(*p_r0)

        top_path.lineTo(itx + gorge_w * 1.12, button_y + th * 0.04)
        top_path.lineTo(itx - gorge_w * 1.12, button_y + th * 0.04)
        top_path.close()

        fill_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(itx, neck_top_y), skia.Point(itx, button_y)],
            colors=[_parse_color(top_hi), _parse_color(top_rgb), _parse_color(top_deep)],
            positions=[0.0, 0.42, 1.0],
        )
        canvas.drawPath(top_path, skia.Paint(Shader=fill_sh, AntiAlias=True))

        if pattern == "stripe":
            canvas.save()
            canvas.clipPath(top_path, doAntiAlias=True)
            step = max(3.5, th * 0.032)
            y_cur = neck_top_y
            st_paint = skia.Paint(Color=_parse_color((*top_trim, 95)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, step * 0.28), AntiAlias=True)
            while y_cur < button_y:
                canvas.drawLine(itx - gorge_w * 1.1, y_cur, itx + gorge_w * 1.1, y_cur, st_paint)
                y_cur += step
            canvas.restore()

        rim_w = max(0.85, tw * (0.0085 if is_lace else 0.006))
        canvas.drawPath(
            rim_path,
            skia.Paint(
                Color=_parse_color((*top_trim, 230 if is_lace else 170)),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=rim_w,
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeJoin=skia.Paint.kRound_Join,
                AntiAlias=True,
            ),
        )
        canvas.restore()
    elif not is_open and pattern == "stripe":
        # Subtle horizontal stripes across standalone T-shirt/sweater front
        canvas.save()
        if not is_3d:
            canvas.clipPath(params["torso_path"], doAntiAlias=True)
        step = max(5.0, th * 0.055)
        y_cur = top_y + th * 0.12
        bot_y = float(params["bot_y"])
        st_paint = skia.Paint(Color=_parse_color((*top_trim, 68)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, step * 0.24), AntiAlias=True)
        while y_cur < bot_y - th * 0.04:
            canvas.drawLine(itx - tw * 0.65, y_cur, itx + tw * 0.65, y_cur, st_paint)
            y_cur += step
        canvas.restore()


def _draw_necklace(canvas: Optional[skia.Canvas], params: Dict[str, Any]) -> None:
    """Renders socketed necklaces (`chain`, `pendant`, `collar`) anchored to the collarbone/sternum."""
    if canvas is None or params.get("is_back"):
        return
    cfg = params.get("cfg")
    if cfg is None:
        return
    style = str(getattr(cfg, "necklace_style", "none") or "none").strip().lower()
    if style in ("", "none"):
        return
    itx = float(params["itx"])
    tw, th = float(params["tw"]), float(params["th"])
    top_y = float(params["top_y"])
    neck_cur_w = float(params["neck_cur_w"])

    raw_nc = getattr(cfg, "necklace_color", None)
    n_rgb = (
        (clamp_u8(raw_nc[0]), clamp_u8(raw_nc[1]), clamp_u8(raw_nc[2]))
        if raw_nc is not None else (226, 190, 98)
    )
    n_hi = (min(255, n_rgb[0] + 36), min(255, n_rgb[1] + 34), min(255, n_rgb[2] + 24))
    n_sh = shade_rgb(n_rgb, 0.58)

    rx = max(5.0, neck_cur_w * 0.56)
    y0 = top_y + th * 0.018
    drop_y = top_y + th * (0.075 if style == "collar" else (0.135 if style == "pendant" else 0.115))
    sw = max(0.85, tw * (0.015 if style == "collar" else 0.0068))

    arc = skia.Path()
    arc.moveTo(float(itx - rx), float(y0))
    arc.quadTo(float(itx), float(drop_y + th * 0.03), float(itx + rx), float(y0))
    canvas.drawPath(
        arc,
        skia.Paint(Color=_parse_color((12, 10, 8, 65)), Style=skia.Paint.kStroke_Style, StrokeWidth=sw * 1.45, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True),
    )
    canvas.drawPath(
        arc,
        skia.Paint(Color=_parse_color(n_rgb), Style=skia.Paint.kStroke_Style, StrokeWidth=sw, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True),
    )
    if style == "pendant":
        pr = max(1.8, tw * 0.022)
        py = drop_y + th * 0.022
        canvas.drawCircle(itx, py + pr * 0.15, pr, skia.Paint(Color=_parse_color(n_sh), AntiAlias=True))
        canvas.drawCircle(itx, py, pr * 0.92, skia.Paint(Color=_parse_color(n_rgb), AntiAlias=True))
        canvas.drawCircle(itx - pr * 0.26, py - pr * 0.26, pr * 0.34, skia.Paint(Color=_parse_color(n_hi), AntiAlias=True))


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
    eff_tw = torso_w * math.cos(yaw * 0.52)
    tw, th = int(round(eff_tw * sc)), int(round(torso_h * sc))
    if tw <= 0 or th <= 0:
        return

    style = config.effective_shirt_style() if hasattr(config, "effective_shirt_style") else getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    r, g, b = (config.effective_outer_color() if hasattr(config, "effective_outer_color") else getattr(config, "shirt_color", (50, 100, 200)))[:3]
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
        _draw_compositional_inner_top(canvas, params)
        _draw_necklace(canvas, params)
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
