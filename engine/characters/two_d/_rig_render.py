"""
Layered Skia draw pass orchestration for limbs, torso, head, hair, and accessories.
"""

from functools import partial
import math
from typing import Any, Tuple

import skia

from engine.core.surface import Surface
from ._clothing_neckwear import (
    draw_collar_neck_bridge,
    draw_dress_neck_bridge,
    should_bridge_collar_neck,
    should_bridge_dress_neck,
)
from ..three_d.renderer import draw_character_3d
from .accessories import _draw_accessories
from .feet import render_character_leg_and_foot
from .hair import _draw_hair, _draw_hair_back_drape
from .hands import render_character_arm_and_hand
from ..palettes import derive_skin_triad
from ..registry import CharacterLayerContext, draw_registered_layers
from ..types import BodyType, HairStyle, HandPose, ShirtStyle


class _RigRenderMixin:
    """Mixin implementing multi-layer body compositing and limb/hair/torso draw passes."""

    def _resolve_end_joint(self, l_part: Any, end_part: Any) -> Tuple[float, float]:
        """Resolves foot or wrist terminal coordinates in character local space."""
        if end_part is not None:
            return end_part.pos
        ang_l = math.radians(l_part.rotation)
        return (
            l_part.pos[0] + l_part.length * self.scale * math.cos(ang_l),
            l_part.pos[1] + l_part.length * self.scale * math.sin(ang_l),
        )

    def _draw_pelvis_bridge_2d(self, surface: Surface, camera=None) -> None:
        """Draws a rounded trouser pelvis/crotch trapezoid bridging the two 2D legs slightly below the shirt hem."""
        canvas = getattr(surface, "canvas", None)
        if canvas is None or self.opacity <= 0:
            return
        u_l = self.body_parts.get("upper_leg_L")
        u_r = self.body_parts.get("upper_leg_R")
        if not u_l or not u_r or not (u_l.visible and u_r.visible):
            return
        _, _, sc = self.resolve_screen_transform(surface, camera)
        lx, ly = self.resolve_point(*u_l.pos, surface, camera)
        rx, ry = self.resolve_point(*u_r.pos, surface, camera)
        thick = max(2.0, 0.5 * (u_l.thickness + u_r.thickness) * sc)
        torso_part = self.body_parts.get("torso")
        rot_deg = float(torso_part.rotation) if torso_part is not None else float(self.rotation)
        rad = math.radians(rot_deg)
        ux_r, uy_r = math.cos(rad), math.sin(rad)
        ux_d, uy_d = -math.sin(rad), math.cos(rad)
        th_px = float(getattr(self, "_torso_h", 76.0)) * sc
        # Hip anchors sit at ~0.44*th; shirt hem is ~0.50*th; extend trapezoid ~0.06*th below hem
        drop = max(thick * 0.72, 0.12 * th_px)
        top_pad = thick * 0.34
        bot_inset = thick * 0.14
        sign_lr = 1.0 if ((rx - lx) * ux_r + (ry - ly) * uy_r) >= 0.0 else -1.0
        tl = (lx - ux_r * top_pad * sign_lr, ly - uy_r * top_pad * sign_lr)
        tr = (rx + ux_r * top_pad * sign_lr, ry + uy_r * top_pad * sign_lr)
        br = (rx - ux_r * bot_inset * sign_lr + ux_d * drop, ry - uy_r * bot_inset * sign_lr + uy_d * drop)
        bl = (lx + ux_r * bot_inset * sign_lr + ux_d * drop, ly + uy_r * bot_inset * sign_lr + uy_d * drop)
        path = skia.Path()
        path.moveTo(float(tl[0]), float(tl[1]))
        path.lineTo(float(tr[0]), float(tr[1]))
        path.lineTo(float(br[0]), float(br[1]))
        path.lineTo(float(bl[0]), float(bl[1]))
        path.close()
        rgb = u_l.color[:3]
        paint = skia.Paint(
            Color=skia.ColorSetARGB(max(0, min(255, int(self.opacity))), int(rgb[0]), int(rgb[1]), int(rgb[2])),
            PathEffect=skia.CornerPathEffect.Make(max(2.0, thick * 0.22)),
            AntiAlias=True,
        )
        canvas.drawPath(path, paint)

    def _draw_legs(self, surface: Surface, camera=None) -> None:
        """Renders shared trouser crotch bridge and left/right legs with trousers, cuffs, and shoes."""
        self._draw_pelvis_bridge_2d(surface, camera)
        _, _, sc = self.resolve_screen_transform(surface, camera)
        cfg = getattr(self, "config", None)
        use_gl = getattr(cfg, "use_gl", True) if cfg else True
        shirt_style = getattr(cfg, "shirt_style", ShirtStyle.T_SHIRT) if cfg else ShirtStyle.T_SHIRT
        is_back = self._is_back_view()

        resolved_feet = getattr(self, "_resolved_foot_angles", None) or {}
        for is_left, side_k, u_key, l_key, foot_key in (
            (True, "L", "upper_leg_L", "lower_leg_L", "foot_L"),
            (False, "R", "upper_leg_R", "lower_leg_R", "foot_R"),
        ):
            u_part = self.body_parts.get(u_key)
            l_part = self.body_parts.get(l_key)
            if not u_part or not l_part or not (u_part.visible and l_part.visible):
                continue
            foot_part = self.body_parts.get(foot_key)
            color = u_part.color
            foot_color = foot_part.color if foot_part else color
            thick = max(2.0, u_part.thickness * sc)
            hx, hy = self.resolve_point(*u_part.pos, surface, camera)
            kx, ky = self.resolve_point(*l_part.pos, surface, camera)
            ax, ay = self.resolve_point(*self._resolve_end_joint(l_part, foot_part), surface, camera)
            shoe_ang = resolved_feet.get(side_k)

            if getattr(self, "enable_stamp_cache", True) and hasattr(surface, "canvas"):
                dkx, dky, dax, day = kx - hx, ky - hy, ax - hx, ay - hy
                pad = max(24, int(math.ceil(thick * 2.4)))
                min_lx, max_lx = int(math.floor(min(0.0, dkx, dax))) - pad, int(math.ceil(max(0.0, dkx, dax))) + pad
                min_ly, max_ly = int(math.floor(min(0.0, dky, day))) - pad, int(math.ceil(max(0.0, dky, day))) + pad
                ox, oy = float(-min_lx), float(-min_ly)
                leg_key = (
                    "leg", is_left, round(dkx, 3), round(dky, 3), round(dax, 3), round(day, 3),
                    round(thick, 3), color, foot_color, shirt_style, self.opacity, use_gl, is_back,
                    None if shoe_ang is None else round(float(shoe_ang), 1),
                )
                build_fn = partial(
                    render_character_leg_and_foot,
                    p0=(ox, oy), p1=(ox + dkx, oy + dky), p2=(ox + dax, oy + day),
                    thickness=thick, pants_color=color, shoe_color=foot_color,
                    shirt_style=shirt_style, is_left=is_left, opacity=self.opacity,
                    use_gl=use_gl, is_back=is_back, shoe_angle_deg=shoe_ang,
                )
                img, draw_ox, draw_oy = self._get_or_build_stamp(leg_key, max_lx - min_lx, max_ly - min_ly, build_fn, ox=ox, oy=oy)
                self._stamp_image(surface, img, hx, hy, draw_ox, draw_oy)
            else:
                render_character_leg_and_foot(
                    surface, (hx, hy), (kx, ky), (ax, ay), thick, color, foot_color,
                    shirt_style=shirt_style, is_left=is_left, opacity=self.opacity,
                    use_gl=use_gl, is_back=is_back, shoe_angle_deg=shoe_ang,
                )

    _MUSCLE_BODY_BASES = {
        BodyType.CHILD: 0.42,
        BodyType.STOCKY: 1.30,
        BodyType.SLIM: 0.92,
        BodyType.TALL: 0.96,
    }

    def _compute_arm_muscle(self) -> float:
        """Returns archetype-calibrated anatomical arm muscle factor."""
        cfg = getattr(self, "config", None)
        if not cfg:
            return 1.05
        btype = getattr(cfg, "body_type", BodyType.AVERAGE)
        cid = getattr(cfg, "character_id", "")
        arm_mul = getattr(cfg, "arm_thickness", 1.0)
        if cid == "child":
            base = 0.42
        elif cid == "athlete":
            base = 1.30
        elif cid == "woman_leader" or type(self).__name__ == "WomanCharacter":
            base = 0.68
        else:
            base = self._MUSCLE_BODY_BASES.get(btype, 1.05)
        return max(0.35, min(1.38, base * (0.72 + 0.28 * arm_mul)))

    def _draw_single_arm(
        self, surface: Surface, camera: Any, is_left: bool, arm_keys: Tuple[str, str, str],
        shared: Tuple[bool, ShirtStyle, bool, float, Tuple[int, int, int], Tuple[int, int, int]],
        mask_shoulder: bool = False, draw_arm: bool = True, draw_hand: bool = True,
    ) -> None:
        """Renders one arm and/or hand via stamp cache or direct Skia drawing."""
        u_part = self.body_parts.get(arm_keys[0])
        l_part = self.body_parts.get(arm_keys[1])
        if not u_part or not l_part or not u_part.visible:
            return
        hand_part = self.body_parts.get(arm_keys[2])
        use_gl, shirt_style, is_back, arm_muscle, default_limb, line_col = shared
        _, _, sc = self.resolve_screen_transform(surface, camera)
        sleeve_col = u_part.color
        skin_col = hand_part.color if hand_part is not None else default_limb
        thick = max(2.0, u_part.thickness * sc)
        sx, sy = self.resolve_point(*u_part.pos, surface, camera)
        ex, ey = self.resolve_point(*l_part.pos, surface, camera)
        wx, wy = self.resolve_point(*self._resolve_end_joint(l_part, hand_part), surface, camera)

        hp = getattr(self, "hand_pose_L" if is_left else "hand_pose_R", HandPose.RELAXED)
        h_open = getattr(self, "hand_open_L" if is_left else "hand_open_R", None)
        if is_left and hp == HandPose.RELAXED and getattr(self, "_thinking_weight", 0.0) > 0.35:
            hp = HandPose.THINKING
            h_open = None
        is_fg = (not is_back) and self._is_arm_front(is_left=is_left)
        bring_sh_front = self._should_bring_shoulder_front(is_left) if mask_shoulder else False
        forearm_only = bool(mask_shoulder and not bring_sh_front)
        wrist_ang = float((getattr(self, "_talk_wrist_offsets", None) or {}).get(arm_keys[2], 0.0))
        wrist_world_lock = False
        aik = (getattr(self, "_arm_ik", None) or {}).get("L" if is_left else "R", {})
        if aik and aik.get("target") is not None and aik.get("wrist_mode") == "world" and float(aik.get("weight", 0.0)) > 1e-4:
            fdx, fdy = wx - ex, wy - ey
            if math.hypot(fdx, fdy) > 1e-3:
                forearm_deg = math.degrees(math.atan2(fdy, fdx))
                target_w = aik["wrist_deg"] if aik.get("wrist_deg") is not None else (180.0 if is_left else 0.0)
                delta = ((float(target_w) - forearm_deg + 180.0) % 360.0) - 180.0
                delta = max(-65.0, min(65.0, delta))
                w_ik = max(0.0, min(1.0, float(aik["weight"])))
                wrist_ang = wrist_ang * (1.0 - w_ik) + delta * w_ik
                wrist_world_lock = True
        cfg = getattr(self, "config", None)
        enable_25d = bool(getattr(cfg, "enable_25d", True)) if cfg else True
        light_ang = float(getattr(cfg, "light_angle", -42.0)) if cfg else -42.0
        depth_int = float(getattr(cfg, "depth_intensity", 1.0)) if cfg else 1.0
        fore_scale = 1.0
        canvas = getattr(surface, "canvas", None)

        if not (getattr(self, "enable_stamp_cache", True) and canvas is not None):
            render_character_arm_and_hand(
                surface, (sx, sy), (ex, ey), (wx, wy), thick, sleeve_col, skin_col,
                shirt_style=shirt_style, hand_pose=hp, is_left=is_left, opacity=self.opacity,
                use_gl=use_gl, is_back=is_back, is_foreground=is_fg, line_color=line_col,
                muscle=arm_muscle, forearm_only=forearm_only, wrist_angle=wrist_ang,
                draw_arm=draw_arm, draw_hand=draw_hand,
                enable_25d=enable_25d, light_angle=light_ang, depth_intensity=depth_int,
                forearm_scale=fore_scale, wrist_world_lock=wrist_world_lock, hand_open=h_open,
            )
        else:
            dex, dey, dwx, dwy = ex - sx, ey - sy, wx - sx, wy - sy
            pad = max(26, int(math.ceil(thick * 2.4)))
            min_lx, max_lx = int(math.floor(min(0.0, dex, dwx))) - pad, int(math.ceil(max(0.0, dex, dwx))) + pad
            min_ly, max_ly = int(math.floor(min(0.0, dey, dwy))) - pad, int(math.ceil(max(0.0, dey, dwy))) + pad
            ox, oy = float(-min_lx), float(-min_ly)
            h_open_key = round(float(h_open), 3) if h_open is not None else None
            arm_key = (
                "arm", is_left, forearm_only, draw_arm, draw_hand, round(dex, 3), round(dey, 3), round(dwx, 3), round(dwy, 3),
                round(thick, 3), sleeve_col, skin_col, line_col, shirt_style, hp, h_open_key,
                round(arm_muscle, 4), round(wrist_ang, 2), wrist_world_lock, is_back, is_fg, self.opacity, use_gl,
                enable_25d, round(light_ang, 1), round(depth_int, 2), round(fore_scale, 3),
            )
            build_fn = partial(
                render_character_arm_and_hand,
                p0=(ox, oy), p1=(ox + dex, oy + dey), p2=(ox + dwx, oy + dwy),
                thickness=thick, sleeve_color=sleeve_col, skin_color=skin_col,
                shirt_style=shirt_style, hand_pose=hp, is_left=is_left,
                opacity=self.opacity, use_gl=use_gl, is_back=is_back,
                is_foreground=is_fg, line_color=line_col, muscle=arm_muscle,
                forearm_only=forearm_only, wrist_angle=wrist_ang,
                draw_arm=draw_arm, draw_hand=draw_hand,
                enable_25d=enable_25d, light_angle=light_ang, depth_intensity=depth_int,
                forearm_scale=fore_scale, wrist_world_lock=wrist_world_lock, hand_open=h_open,
            )
            img, draw_ox, draw_oy = self._get_or_build_stamp(arm_key, max_lx - min_lx, max_ly - min_ly, build_fn, ox=ox, oy=oy)
            self._stamp_image(surface, img, sx, sy, draw_ox, draw_oy)

        # Tailored circular shoulder scye seam / armhole curve fusing foreground shoulders into torso cloth
        if draw_arm and mask_shoulder and bring_sh_front and not is_back and canvas is not None:
            if shirt_style in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT, ShirtStyle.HOODIE):
                inw_s = 1.0 if is_left else -1.0
                r_sh = thick * 0.48
                comp_v = float(getattr(self.body_parts.get("torso"), "sh_lift_l" if is_left else "sh_lift_r", 0.0))
                seam_fade = max(0.25, 1.0 - 0.65 * max(0.0, (comp_v - 0.35) / 0.65))
                p_top_s = (float(sx - inw_s * (r_sh * 0.04)), float(sy - r_sh * 0.86))
                p_bot_s = (float(sx + inw_s * (r_sh * 0.24)), float(sy + r_sh * 0.78))
                seam = skia.Path()
                seam.moveTo(*p_top_s)
                seam.cubicTo(
                    float(sx + inw_s * (r_sh * 0.48)), float(sy - r_sh * 0.46),
                    float(sx + inw_s * (r_sh * 0.56)), float(sy + r_sh * 0.28),
                    *p_bot_s,
                )
                eff_a = max(0.0, min(1.0, self.opacity / 255.0))
                seam_dark = tuple(max(0, min(255, int(round(c * 0.65)))) for c in sleeve_col[:3])
                peak_sa = int(round(68 * seam_fade * eff_a))
                seam_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(*p_top_s), skia.Point(*p_bot_s)],
                    colors=[
                        skia.ColorSetARGB(0, *seam_dark),
                        skia.ColorSetARGB(peak_sa, *seam_dark),
                        skia.ColorSetARGB(int(round(peak_sa * 0.85)), *seam_dark),
                        skia.ColorSetARGB(0, *seam_dark),
                    ],
                    positions=[0.0, 0.28, 0.72, 1.0],
                )
                canvas.drawPath(
                    seam,
                    skia.Paint(
                        Shader=seam_grad,
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(1.0, float(thick * 0.046)),
                        StrokeCap=skia.Paint.kRound_Cap,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, float(thick * 0.045))),
                        AntiAlias=True,
                    ),
                )

        # For contrasting sleeveless tank tops in front, keep a small front shoulder-strap overlap over p0
        if draw_arm and mask_shoulder and not forearm_only and shirt_style == ShirtStyle.TANK_TOP and canvas is not None:
            r_sh = thick * 0.54
            strap = skia.Path()
            strap.addOval(skia.Rect.MakeXYWH(
                float(sx - r_sh * (0.20 if is_left else 0.90)), float(sy - r_sh * 1.15),
                float(r_sh * 1.10), float(r_sh * 1.10),
            ))
            canvas.save()
            torso = self.body_parts.get("torso")
            if torso is not None:
                tx, ty = self.resolve_point(*torso.pos, surface, camera)
                t_path = torso.get_path(sc=sc)
                t_rot = float(torso.rotation)
                canvas.translate(float(tx), float(ty))
                if abs(t_rot) > 0.01:
                    canvas.rotate(t_rot)
                canvas.clipPath(t_path, doAntiAlias=True)
                if abs(t_rot) > 0.01:
                    canvas.rotate(-t_rot)
                canvas.translate(float(-tx), float(-ty))
            strap_col = torso.color if torso is not None else getattr(self.config, "shirt_color", sleeve_col)
            canvas.drawPath(strap, skia.Paint(Color=skia.ColorSetARGB(int(self.opacity), *strap_col[:3]), AntiAlias=True))
            canvas.restore()

    def _draw_arms(
        self, surface: Surface, camera=None, mask_shoulder: bool = False,
        draw_arm: bool = True, draw_hand: bool = True,
    ) -> None:
        """Renders left and right arms and/or hands according to separation flags."""
        use_gl = getattr(self.config, "use_gl", True) if getattr(self, "config", None) else True
        shirt_style = getattr(self.config, "shirt_style", ShirtStyle.T_SHIRT) if getattr(self, "config", None) else ShirtStyle.T_SHIRT
        triad = derive_skin_triad(self.config.get_skin())
        default_limb = self.config.get_limb_skin_color() if hasattr(self.config, "get_limb_skin_color") else triad["limb"]
        line_col = self.config.get_skin_line_color() if hasattr(self.config, "get_skin_line_color") else triad["line"]
        shared = (use_gl, shirt_style, self._is_back_view(), self._compute_arm_muscle(), default_limb, line_col)
        for is_left, keys in (
            (True, ("upper_arm_L", "lower_arm_L", "hand_L")),
            (False, ("upper_arm_R", "lower_arm_R", "hand_R")),
        ):
            self._draw_single_arm(
                surface, camera, is_left, keys, shared,
                mask_shoulder=mask_shoulder, draw_arm=draw_arm, draw_hand=draw_hand,
            )

    def _should_bring_shoulder_front(self, is_left: bool) -> bool:
        """Brings the full upper arm forward only during thinking or large (>20 deg) shoulder rotations."""
        if is_left and getattr(self, "_thinking_weight", 0.0) > 0.30:
            return True
        u_part = self.body_parts.get("upper_arm_L" if is_left else "upper_arm_R")
        l_part = self.body_parts.get("lower_arm_L" if is_left else "lower_arm_R")
        if not u_part or not l_part:
            return False
        dx, dy = l_part.pos[0] - u_part.pos[0], l_part.pos[1] - u_part.pos[1]
        if math.hypot(dx, dy) <= 1e-4:
            return False
        arm_deg = math.degrees(math.atan2(dy, dx)) - self.rotation
        rest_deg = 105.0 if is_left else 75.0
        rot_delta = abs(((arm_deg - rest_deg + 180.0) % 360.0) - 180.0)
        return rot_delta > 20.0

    def _is_arm_front(self, is_left: bool) -> bool:
        """Returns whether an arm should render in front of the torso."""
        if self._is_back_view():
            return False
        if is_left and getattr(self, "_thinking_weight", 0.0) > 0.30:
            return True

        u_part = self.body_parts.get("upper_arm_L" if is_left else "upper_arm_R")
        l_part = self.body_parts.get("lower_arm_L" if is_left else "lower_arm_R")
        h_part = self.body_parts.get("hand_L" if is_left else "hand_R")
        if not u_part or not l_part:
            return False

        sx, sy = u_part.pos
        ex, ey = l_part.pos
        hx, hy = h_part.pos if h_part else (ex, ey)
        if abs(self.rotation) > 1e-4:
            rad = math.radians(-self.rotation)
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            edx = (ex - sx) * cos_r - (ey - sy) * sin_r
            hdx = (hx - sx) * cos_r - (hy - sy) * sin_r
        else:
            edx, hdx = ex - sx, hx - sx

        deadband = max(2.0, 0.04 * self.scale_factor * self.scale)
        elbow_in = (edx > deadband) if is_left else (edx < -deadband)
        if elbow_in:
            return True
        hand_in = (hdx > deadband) if is_left else (hdx < -deadband)
        if hand_in:
            # Keep shoulder behind torso when arm is abducted high overhead (e.g. waving beside head)
            u_len = max(1.0, u_part.length * self.scale)
            edy = (ey - sy) if abs(self.rotation) <= 1e-4 else ((ex - sx) * math.sin(math.radians(-self.rotation)) + (ey - sy) * math.cos(math.radians(-self.rotation)))
            return edy >= -0.20 * u_len
        return False

    def _stamp_hair_back(self, ss: Surface, ox: float, oy: float, sc: float, head_yaw: float = 0.0) -> None:
        """Renders back-draped long hair onto a target surface aligned with 3D cranial yaw."""
        _draw_hair_back_drape(ss, ox, oy, self._head_w, self._head_h, sc, self.config, self.opacity, head_yaw=head_yaw)

    def _needs_shirt_details(self, is_back: bool) -> bool:
        """Returns whether chest/back clothing details render for this view direction."""
        cfg = getattr(self, "config", None)
        has_custom_torso = bool(getattr(cfg, "custom_torso_layers", ())) if cfg else False
        return (not is_back) or (getattr(cfg, "shirt_style", None) == ShirtStyle.HOODIE) or has_custom_torso

    def _stamp_torso_layer(
        self, ss: Surface, torso_part: Any, ox: float, oy: float, sc_torso: float, is_back: bool,
        body_yaw: float = 0.0, sh_lift_l: float = 0.0, sh_lift_r: float = 0.0,
        spine_bend: float = 0.0, pelvis_tilt: float = 0.0,
    ) -> None:
        """Renders torso geometry and shirt/neckwear overlay onto a target surface."""
        if torso_part.visible and torso_part.opacity > 0:
            torso_part.draw(ss, render_pose=(ox, oy, float(sc_torso), 0.0))
        if self._needs_shirt_details(is_back):
            self._draw_shirt_details(
                ss, ox, oy, float(sc_torso), body_yaw=body_yaw,
                sh_lift_l=sh_lift_l, sh_lift_r=sh_lift_r,
                spine_bend=spine_bend, pelvis_tilt=pelvis_tilt,
                is_back=is_back,
            )

    def _stamp_hair_and_acc(
        self, target_surf: Surface, cx: float, cy: float, sc: float, is_back: bool,
        head_yaw: float = 0.0, pitch_dy_px: float = 0.0, glasses_mode: str = "all",
        ear_pitch_dy: float = 0.0,
    ) -> None:
        """Renders front/back hair and accessories in correct occlusion order with 2.5D yaw and pitch parallax."""
        if glasses_mode == "glasses_only":
            _draw_accessories(
                target_surf, cx, cy, self._head_w, self._head_h, sc, self.config,
                self.opacity, back_view=is_back, draw_glasses=True, draw_hat=False, head_yaw=head_yaw,
                ear_pitch_dy=ear_pitch_dy,
            )
            return

        include_glasses = self.config.glasses and (glasses_mode != "hair_only")
        is_front_long = (not is_back) and (self.config.hair_style == HairStyle.LONG)
        if is_front_long and include_glasses:
            _draw_accessories(
                target_surf, cx, cy + pitch_dy_px, self._head_w, self._head_h, sc, self.config,
                self.opacity, back_view=is_back, draw_glasses=True, draw_hat=False, head_yaw=head_yaw,
                ear_pitch_dy=-pitch_dy_px,
            )
            _draw_hair(target_surf, cx, cy + 0.38 * pitch_dy_px, self._head_w, self._head_h, sc, self.config, self.opacity, back_view=is_back, head_yaw=head_yaw)
            if self.config.hat:
                _draw_accessories(
                    target_surf, cx, cy + 0.38 * pitch_dy_px, self._head_w, self._head_h, sc, self.config,
                    self.opacity, back_view=is_back, draw_glasses=False, draw_hat=True, head_yaw=head_yaw,
                )
        else:
            _draw_hair(target_surf, cx, cy + 0.38 * pitch_dy_px, self._head_w, self._head_h, sc, self.config, self.opacity, back_view=is_back, head_yaw=head_yaw)
            if include_glasses:
                _draw_accessories(
                    target_surf, cx, cy + pitch_dy_px,
                    self._head_w, self._head_h, sc, self.config,
                    self.opacity, back_view=is_back, draw_glasses=True, draw_hat=False, head_yaw=head_yaw,
                    ear_pitch_dy=-pitch_dy_px,
                )
            if self.config.hat:
                _draw_accessories(
                    target_surf, cx, cy + 0.38 * pitch_dy_px,
                    self._head_w, self._head_h, sc, self.config,
                    self.opacity, back_view=is_back, draw_glasses=False, draw_hat=True, head_yaw=head_yaw,
                )

        custom_head = getattr(self.config, "custom_head_layers", ()) or ()
        if custom_head:
            canvas = getattr(target_surf, "canvas", None)
            ctx = CharacterLayerContext(
                surface=target_surf,
                canvas=canvas,
                cx=float(cx),
                cy=float(cy),
                width=float(self._head_w),
                height=float(self._head_h),
                sc=float(sc),
                config=self.config,
                opacity=int(self.opacity),
                yaw=float(head_yaw),
                is_back=bool(is_back),
            )
            draw_registered_layers(tuple(custom_head), ctx)

    def _draw_custom_face_layers(self, surface: Surface, camera: Any, is_back: bool) -> None:
        """Draws registered client-specific facial overlay layers in the head coordinate frame."""
        cfg = getattr(self, "config", None)
        custom_face = getattr(cfg, "custom_face_layers", ()) if cfg is not None else ()
        if not custom_face or is_back or "head" not in self.body_parts:
            return
        head_part = self.body_parts["head"]
        hx, hy = self.resolve_point(*head_part.pos, surface, camera)
        _, _, sc = self.resolve_screen_transform(surface, camera)
        head_yaw = self._effective_head_yaw() if hasattr(self, "_effective_head_yaw") else 0.0
        eff_head_rot = float(head_part.rotation)
        canvas = getattr(surface, "canvas", None)
        if canvas is not None:
            canvas.save()
            canvas.translate(float(hx), float(hy))
            if abs(eff_head_rot) > 0.01:
                canvas.rotate(eff_head_rot)
        try:
            ctx = CharacterLayerContext(
                surface=surface,
                canvas=canvas,
                cx=0.0,
                cy=0.0,
                width=float(self._head_w),
                height=float(self._head_h),
                sc=float(sc),
                config=cfg,
                opacity=int(self.opacity),
                yaw=float(head_yaw),
                is_back=False,
            )
            draw_registered_layers(tuple(custom_face), ctx)
        finally:
            if canvas is not None:
                canvas.restore()

    def _draw_hair_back_pass(self, surface: Surface, camera: Any, use_cache: bool, cfg_key: Any, eff_head_rot: float, is_back: bool) -> None:
        """Draws the back hair drape behind the neck and shoulders when visible."""
        if is_back or "head" not in self.body_parts or getattr(self.config, "hair_style", None) != HairStyle.LONG:
            return
        hx, hy = self.resolve_point(*self.body_parts["head"].pos, surface, camera)
        _, _, sc = self.resolve_screen_transform(surface, camera)
        head_yaw = self._effective_head_yaw() if hasattr(self, "_effective_head_yaw") else 0.0
        hair_rot = eff_head_rot + float(getattr(self, "_talk_hair_lag", 0.0))
        canvas = surface.canvas if hasattr(surface, "canvas") else None
        if use_cache:
            hw_px, hh_px = self._head_w * sc, self._head_h * sc
            sw = max(16, int(math.ceil(hw_px * 2.0)) + 32)
            sh = max(16, int(math.ceil(hh_px * 2.9)) + 32)
            ox, oy = float(sw // 2), float(int(math.ceil(hh_px * 0.9)) + 16)
            hb_key = ("hair_back", cfg_key, round(self._head_w, 4), round(self._head_h, 4), round(sc, 5), round(head_yaw, 3), self.opacity)
            img, draw_ox, draw_oy = self._get_or_build_stamp(
                hb_key, sw, sh, partial(self._stamp_hair_back, ox=ox, oy=oy, sc=sc, head_yaw=head_yaw), ox=ox, oy=oy,
            )
            self._stamp_image(surface, img, hx, hy, draw_ox, draw_oy, rot_deg=hair_rot)
            return

        if canvas is not None and abs(hair_rot) > 1e-3:
            canvas.save()
            canvas.translate(float(hx), float(hy))
            canvas.rotate(hair_rot)
            canvas.translate(float(-hx), float(-hy))
        self._stamp_hair_back(surface, hx, hy, sc, head_yaw=head_yaw)
        if canvas is not None and abs(hair_rot) > 1e-3:
            canvas.restore()

    def _draw_torso_pass(self, surface: Surface, camera: Any, use_cache: bool, cfg_key: Any, is_back: bool) -> None:
        """Draws the torso and shirt/neckwear detail overlay via stamp cache or direct canvas."""
        torso_part = self.body_parts.get("torso")
        if not torso_part:
            return
        tx, ty = self.resolve_point(*torso_part.pos, surface, camera)
        _, _, sc_torso = self.resolve_screen_transform(surface, camera)
        body_yaw = self._effective_body_yaw() if hasattr(self, "_effective_body_yaw") else 0.0
        sh_ll = float(getattr(torso_part, "sh_lift_l", 0.0))
        sh_lr = float(getattr(torso_part, "sh_lift_r", 0.0))
        s_bend = float(getattr(torso_part, "spine_bend", 0.0))
        p_tilt = float(getattr(torso_part, "pelvis_tilt", 0.0))
        canvas = surface.canvas if hasattr(surface, "canvas") else None

        is_undeformed = (
            sh_ll <= 1e-3 and sh_lr <= 1e-3
            and abs(s_bend) <= 1e-4 and abs(p_tilt) <= 1e-3
        )
        if use_cache and sc_torso > 0 and is_undeformed:
            tw_px, th_px = self._torso_w * sc_torso, self._torso_h * sc_torso
            pad_x, pad_y = max(24, int(math.ceil(tw_px * 0.30))), max(24, int(math.ceil(th_px * 0.30)))
            sw, sh = max(16, int(math.ceil(tw_px)) + pad_x * 2), max(16, int(math.ceil(th_px)) + pad_y * 2)
            ox, oy = float(sw // 2), float(sh // 2)
            t_key = (
                "torso_shirt", cfg_key, round(self._torso_w, 4), round(self._torso_h, 4), round(sc_torso, 5),
                round(body_yaw, 2), sh_ll, sh_lr, torso_part.color, torso_part.visible, torso_part.opacity,
                getattr(torso_part, "border_radius", 0.0), is_back, self.opacity, type(self).__name__,
            )
            build_fn = partial(
                self._stamp_torso_layer, torso_part=torso_part, ox=ox, oy=oy, sc_torso=sc_torso,
                is_back=is_back, body_yaw=body_yaw, sh_lift_l=sh_ll, sh_lift_r=sh_lr,
                spine_bend=s_bend, pelvis_tilt=p_tilt,
            )
            img, draw_ox, draw_oy = self._get_or_build_stamp(t_key, sw, sh, build_fn, ox=ox, oy=oy)
            self._stamp_image(surface, img, tx, ty, draw_ox, draw_oy, rot_deg=float(torso_part.rotation))
            return

        torso_part.draw(surface, camera)
        if self._needs_shirt_details(is_back):
            torso_rot = float(torso_part.rotation)
            if canvas is not None and abs(torso_rot) > 1e-3:
                canvas.save()
                canvas.translate(float(tx), float(ty))
                canvas.rotate(torso_rot)
                canvas.translate(float(-tx), float(-ty))
            self._draw_shirt_details(
                surface, tx, ty, sc_torso, body_yaw=body_yaw,
                sh_lift_l=sh_ll, sh_lift_r=sh_lr, spine_bend=s_bend, pelvis_tilt=p_tilt,
                is_back=is_back,
            )
            if canvas is not None and abs(torso_rot) > 1e-3:
                canvas.restore()

    def _draw_hair_acc_pass(self, surface: Surface, camera: Any, use_cache: bool, cfg_key: Any, eff_head_rot: float, is_back: bool) -> None:
        """Draws hair and accessories (glasses, hats) above the head and face."""
        hx, hy = self.resolve_point(*self.body_parts["head"].pos, surface, camera)
        _, _, sc = self.resolve_screen_transform(surface, camera)
        head_yaw = self._effective_head_yaw() if hasattr(self, "_effective_head_yaw") else 0.0
        eff_pitch = max(-0.5, min(0.5, float(getattr(self, "_talk_head_pitch", 0.0))))
        pitch_dy_px = -eff_pitch * (self._head_h * sc * 0.026)
        canvas = surface.canvas if hasattr(surface, "canvas") else None
        if use_cache and sc > 0:
            hw_px, hh_px = self._head_w * sc, self._head_h * sc
            pad_x = max(24, int(math.ceil(hw_px * 1.25)))
            top_pad = max(28, int(math.ceil(hh_px * (1.85 if self.config.hat else 0.95))))
            bot_pad = max(24, int(math.ceil(hh_px * 1.55)))
            sw, sh = max(16, int(math.ceil(hw_px)) + pad_x * 2), max(16, int(math.ceil(hh_px)) + top_pad + bot_pad)
            ox, oy = float(sw // 2), float(top_pad) + hh_px * 0.5
            base_key = (cfg_key, round(self._head_w, 4), round(self._head_h, 4), round(sc, 5), round(head_yaw, 3), is_back, self.opacity)
            if self.config.glasses:
                hr = math.radians(eff_head_rot)
                gdx, gdy = -pitch_dy_px * math.sin(hr), pitch_dy_px * math.cos(hr)
                hdx, hdy = -(0.38 * pitch_dy_px) * math.sin(hr), (0.38 * pitch_dy_px) * math.cos(hr)
                q_ear_dy = round(-pitch_dy_px * 2.0) * 0.5
                is_front_long = (not is_back) and (self.config.hair_style == HairStyle.LONG)
                gl_img, gl_ox, gl_oy = self._get_or_build_stamp(
                    ("glasses", *base_key, q_ear_dy), sw, sh,
                    partial(self._stamp_hair_and_acc, cx=ox, cy=oy, sc=sc, is_back=is_back, head_yaw=head_yaw, glasses_mode="glasses_only", ear_pitch_dy=q_ear_dy),
                    ox=ox, oy=oy,
                )
                ha_img, ha_ox, ha_oy = self._get_or_build_stamp(
                    ("hair_only", *base_key), sw, sh,
                    partial(self._stamp_hair_and_acc, cx=ox, cy=oy, sc=sc, is_back=is_back, head_yaw=head_yaw, glasses_mode="hair_only"),
                    ox=ox, oy=oy,
                )
                if is_front_long:
                    self._stamp_image(surface, gl_img, hx + gdx, hy + gdy, gl_ox, gl_oy, rot_deg=eff_head_rot)
                    self._stamp_image(surface, ha_img, hx + hdx, hy + hdy, ha_ox, ha_oy, rot_deg=eff_head_rot)
                else:
                    self._stamp_image(surface, ha_img, hx + hdx, hy + hdy, ha_ox, ha_oy, rot_deg=eff_head_rot)
                    self._stamp_image(surface, gl_img, hx + gdx, hy + gdy, gl_ox, gl_oy, rot_deg=eff_head_rot)
                return
            img, draw_ox, draw_oy = self._get_or_build_stamp(
                ("hair_acc", *base_key), sw, sh,
                partial(self._stamp_hair_and_acc, cx=ox, cy=oy, sc=sc, is_back=is_back, head_yaw=head_yaw),
                ox=ox, oy=oy,
            )
            hr = math.radians(eff_head_rot)
            hdx, hdy = -(0.38 * pitch_dy_px) * math.sin(hr), (0.38 * pitch_dy_px) * math.cos(hr)
            self._stamp_image(surface, img, hx + hdx, hy + hdy, draw_ox, draw_oy, rot_deg=eff_head_rot)
            return

        if canvas is not None and abs(eff_head_rot) > 1e-3:
            canvas.save()
            canvas.translate(float(hx), float(hy))
            canvas.rotate(eff_head_rot)
            canvas.translate(float(-hx), float(-hy))
        self._stamp_hair_and_acc(surface, hx, hy, sc, is_back, head_yaw=head_yaw, pitch_dy_px=pitch_dy_px)
        if canvas is not None and abs(eff_head_rot) > 1e-3:
            canvas.restore()

    def _draw_foreground_arm_shadows(self, surface: Surface, camera: Any, left_front: bool, right_front: bool) -> None:
        """Draws soft 2.5D cast shadows under foreground arms onto the torso/head layers."""
        cfg = getattr(self, "config", None)
        if not cfg or not getattr(cfg, "enable_25d", True):
            return
        depth = float(getattr(cfg, "depth_intensity", 1.0))
        if depth <= 0.01 or self.opacity <= 0:
            return
        canvas = getattr(surface, "canvas", None)
        torso = self.body_parts.get("torso")
        if canvas is None or torso is None:
            return

        _, _, sc = self.resolve_screen_transform(surface, camera)
        tx, ty = self.resolve_point(*torso.pos, surface, camera)
        torso_path = torso.get_path(sc=sc)
        t_rot = float(torso.rotation)
        canvas.save()
        canvas.translate(float(tx), float(ty))
        if abs(t_rot) > 0.01:
            canvas.rotate(t_rot)
        canvas.clipPath(torso_path, doAntiAlias=True)
        if abs(t_rot) > 0.01:
            canvas.rotate(-t_rot)
        canvas.translate(float(-tx), float(-ty))

        ang = math.radians(float(getattr(cfg, "light_angle", -42.0)))
        dx_sh = -math.cos(ang) * 6.5 * sc
        dy_sh = -math.sin(ang) * 6.5 * sc
        sh_alpha = max(0, min(255, int(round(28 * depth * (self.opacity / 255.0)))))
        for is_front, is_left_s, u_key, l_key, hand_key in (
            (left_front, True, "upper_arm_L", "lower_arm_L", "hand_L"),
            (right_front, False, "upper_arm_R", "lower_arm_R", "hand_R"),
        ):
            if not is_front:
                continue
            u_p = self.body_parts.get(u_key)
            l_p = self.body_parts.get(l_key)
            h_p = self.body_parts.get(hand_key)
            if not u_p or not l_p:
                continue
            p0 = self.resolve_point(*u_p.pos, surface, camera)
            p1 = self.resolve_point(*l_p.pos, surface, camera)
            p2 = self.resolve_point(*self._resolve_end_joint(l_p, h_p), surface, camera)
            # Skip overhead torso shadow when arm is lifted away above the chest
            if (p1[1] < p0[1] - 0.12 * u_p.length * sc) and (p2[1] < p0[1]):
                continue
            sw = max(2.0, u_p.thickness * sc * 0.72)
            path = skia.Path()
            if self._should_bring_shoulder_front(is_left_s):
                s_pt = (0.45 * p0[0] + 0.55 * p1[0] + dx_sh, 0.45 * p0[1] + 0.55 * p1[1] + dy_sh)
                e_pt = (p2[0] + dx_sh, p2[1] + dy_sh)
                path.moveTo(float(s_pt[0]), float(s_pt[1]))
                path.quadTo(float(p1[0] + dx_sh), float(p1[1] + dy_sh), float(e_pt[0]), float(e_pt[1]))
                sh_grad = skia.GradientShader.MakeLinear(
                    points=[skia.Point(float(s_pt[0]), float(s_pt[1])), skia.Point(float(0.5 * (p1[0] + e_pt[0])), float(0.5 * (p1[1] + e_pt[1])))],
                    colors=[skia.ColorSetARGB(0, 8, 10, 20), skia.ColorSetARGB(sh_alpha, 8, 10, 20)],
                    positions=[0.0, 1.0],
                )
                sh_paint = skia.Paint(
                    Shader=sh_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=float(sw),
                    StrokeCap=skia.Paint.kRound_Cap,
                    StrokeJoin=skia.Paint.kRound_Join,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.2, sw * 0.48)),
                    AntiAlias=True,
                )
            else:
                path.moveTo(float(0.86 * p1[0] + 0.14 * p2[0] + dx_sh), float(0.86 * p1[1] + 0.14 * p2[1] + dy_sh))
                path.lineTo(float(p2[0] + dx_sh), float(p2[1] + dy_sh))
                sh_paint = skia.Paint(
                    Color=skia.ColorSetARGB(sh_alpha, 8, 10, 20),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=float(sw),
                    StrokeCap=skia.Paint.kRound_Cap,
                    StrokeJoin=skia.Paint.kRound_Join,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.2, sw * 0.48)),
                    AntiAlias=True,
                )
            canvas.drawPath(path, sh_paint)
        canvas.restore()

    def _set_parts_visible(self, part_names: tuple, visible: bool) -> None:
        """Sets visibility flags on existing character body_parts entries."""
        for part in part_names:
            if part in self.body_parts:
                self.body_parts[part].visible = visible

    def _draw_layers(self, surface: Surface, camera=None) -> None:
        """Executes the ordered front/back body layering pass (or Option B 3D manifold pass)."""
        cfg = getattr(self, "config", None)
        if cfg is not None and getattr(cfg, "enable_3d_body", True) and getattr(cfg, "use_gl", True):
            if draw_character_3d(self, surface, camera):
                return
            raise RuntimeError(
                "3D character rendering failed (ModernGL context/renderer unavailable); "
                "legacy 2D character fallback is disabled."
            )
        is_back = self._is_back_view()
        self._draw_legs(surface, camera)
        canvas = surface.canvas if hasattr(surface, "canvas") else None
        use_cache = getattr(self, "enable_stamp_cache", True) and canvas is not None
        cfg_key = self._config_cache_key() if use_cache else None
        eff_head_rot = float(self.body_parts["head"].rotation) if "head" in self.body_parts else (
            self.rotation + float(self.joint_angles.get("head", 0.0)) + float(getattr(self, "_talk_pitch_offset", 0.0))
        )
        self._draw_hair_back_pass(surface, camera, use_cache, cfg_key, eff_head_rot, is_back)

        left_front = False if is_back else self._is_arm_front(is_left=True)
        right_front = False if is_back else self._is_arm_front(is_left=False)
        l_parts = ("upper_arm_L", "lower_arm_L", "hand_L")
        r_parts = ("upper_arm_R", "lower_arm_R", "hand_R")
        leg_parts = ("upper_leg_L", "lower_leg_L", "foot_L", "upper_leg_R", "lower_leg_R", "foot_R")

        # Keep shoulder/upper-arm behind torso when arm hasn't rotated past threshold; in front view,
        # omit hands from behind-torso pass so hands always stay in front of torso/clothes.
        l_behind = (not left_front) or (not self._should_bring_shoulder_front(True))
        r_behind = (not right_front) or (not self._should_bring_shoulder_front(False))
        self._set_parts_visible(l_parts, l_behind)
        self._set_parts_visible(r_parts, r_behind)
        self._draw_arms(surface, camera, mask_shoulder=False, draw_arm=True, draw_hand=is_back)

        self._set_parts_visible(l_parts + r_parts + leg_parts, False)
        for head_part in ("neck", "head"):
            if head_part in self.body_parts:
                self.body_parts[head_part].is_back_view = is_back

        bridge_neck = should_bridge_collar_neck(cfg, is_back, surface)
        bridge_dress = should_bridge_dress_neck(cfg, is_back, surface)
        if "neck" in self.body_parts and not bridge_neck:
            self.body_parts["neck"].draw(surface, camera)
        self._draw_torso_pass(surface, camera, use_cache, cfg_key, is_back)
        if bridge_dress and "neck" in self.body_parts and "torso" in self.body_parts:
            t_part = self.body_parts["torso"]
            tx_s, ty_s = self.resolve_point(*t_part.pos, surface, camera)
            _, _, sc_t = self.resolve_screen_transform(surface, camera)
            b_yaw = self._effective_body_yaw() if hasattr(self, "_effective_body_yaw") else 0.0
            draw_dress_neck_bridge(
                surface, camera, self.body_parts["neck"], cfg,
                (tx_s, ty_s), self._torso_w, self._torso_h, sc_t,
                torso_rot=float(t_part.rotation), body_yaw=b_yaw, is_3d=False,
            )
        if bridge_neck and "neck" in self.body_parts and "torso" in self.body_parts:
            t_part = self.body_parts["torso"]
            tx_s, ty_s = self.resolve_point(*t_part.pos, surface, camera)
            _, _, sc_t = self.resolve_screen_transform(surface, camera)
            b_yaw = self._effective_body_yaw() if hasattr(self, "_effective_body_yaw") else 0.0
            draw_collar_neck_bridge(
                surface, camera, self.body_parts["neck"], cfg,
                (tx_s, ty_s), self._torso_w, self._torso_h, sc_t,
                torso_rot=float(t_part.rotation), body_yaw=b_yaw, is_3d=False, opacity=255,
                is_back=is_back,
            )

        # Render any behind-torso arms' hands cleanly in front of torso/cloth, keeping sleeves untouched.
        is_thinking_front = (not is_back) and left_front and getattr(self, "_thinking_weight", 0.0) > 0.15
        non_think_l = left_front and not is_thinking_front
        if not is_back:
            hand_only_l = (not left_front) and (not is_thinking_front)
            hand_only_r = not right_front
            if hand_only_l or hand_only_r:
                self._set_parts_visible(l_parts, hand_only_l)
                self._set_parts_visible(r_parts, hand_only_r)
                self._draw_arms(surface, camera, mask_shoulder=False, draw_arm=False, draw_hand=True)
            if non_think_l or right_front:
                self._draw_foreground_arm_shadows(surface, camera, non_think_l, right_front)
                self._set_parts_visible(l_parts, non_think_l)
                self._set_parts_visible(r_parts, right_front)
                self._draw_arms(surface, camera, mask_shoulder=True, draw_arm=True, draw_hand=True)

        if "head" in self.body_parts:
            self.body_parts["head"].draw(surface, camera)
        if not is_back:
            for feat in self.facial_features.values():
                feat.draw(surface, camera)
            self._draw_custom_face_layers(surface, camera, is_back)
        if "head" in self.body_parts:
            self._draw_hair_acc_pass(surface, camera, use_cache, cfg_key, eff_head_rot, is_back)

        if is_thinking_front:
            self._draw_foreground_arm_shadows(surface, camera, True, False)
            self._set_parts_visible(l_parts, True)
            self._set_parts_visible(r_parts, False)
            self._draw_arms(surface, camera, mask_shoulder=True)

        self._set_parts_visible(leg_parts + l_parts + r_parts, True)

    def draw(self, surface: Surface, camera=None) -> None:
        """Draws the character with optional contact shadow and alpha-composited fading."""
        if not self.visible or self.opacity <= 0:
            return
        self.update_pose()
        if getattr(self.config, "drop_shadow", False):
            self._draw_contact_shadow(surface, camera)

        composite_layer = getattr(self.config, "composite_layer", False)
        if self.opacity >= 255 and not composite_layer:
            self._draw_layers(surface, camera)
            if getattr(self, "show_eyeline", False) and not self._is_back_view():
                self._draw_eyeline(surface, camera)
            return

        bx, by, bw, bh = self.get_bounding_box()
        bx, by = self.resolve_point(bx, by, surface, camera)
        zoom = self.resolve_zoom(surface, camera)
        pad = max(16, int(32 * zoom))
        layer_bounds = skia.Rect(float(bx - pad), float(by - pad), float(bx + bw * zoom + pad), float(by + bh * zoom + pad))

        canvas = getattr(surface, "canvas", surface)
        canvas.saveLayerAlpha(layer_bounds, max(0, min(255, int(self.opacity))))
        saved_opacity = self.opacity
        self.opacity = 255
        try:
            self._draw_layers(surface, camera)
        finally:
            self.opacity = saved_opacity
            canvas.restore()

        if getattr(self, "show_eyeline", False) and not self._is_back_view():
            self._draw_eyeline(surface, camera)


__all__ = ["_RigRenderMixin"]
