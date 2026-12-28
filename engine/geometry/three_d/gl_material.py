"""
Hardware 3D PBR Material Specifications and Presets.
"""

from typing import Tuple

from engine.shaders import shared_gl_context

try:
    import moderngl as _moderngl
    _GL_RELEASE_ERRS: Tuple[type, ...] = (_moderngl.Error, AttributeError, RuntimeError, OSError)
except ImportError:
    _GL_RELEASE_ERRS = (AttributeError, RuntimeError, OSError)

_MATERIAL_TEX_SLOTS = (
    ("_gl_albedo_tex", "_gl_albedo_tex_source"),
    ("_gl_normal_tex", "_gl_normal_tex_source"),
    ("_gl_roughness_tex", "_gl_roughness_tex_source"),
    ("_gl_metallic_tex", "_gl_metallic_tex_source"),
    ("_gl_mr_tex", "_gl_mr_tex_source"),
)


class GL3DMaterial:
    """
    Shading and material parameters for hardware-accelerated 3D objects.
    Combines microfacet GGX PBR, studio environment reflections, opt-in clearcoat,
    HDR emissive bloom support, and optional PBR texture maps.
    """

    def __init__(
        self,
        color: Tuple[float, float, float, float] = (0.25, 0.70, 1.0, 1.0),
        opacity: float = 1.0,
        roughness: float = 0.32,
        metallic: float = 0.06,
        **opts,
    ):
        """Initialize instance state."""
        self.color = color
        self.opacity = float(opacity)
        self.base_opacity = float(opts.pop("base_opacity", opacity))
        self.roughness = float(roughness)
        m_val = 0.06 if callable(metallic) else metallic
        self.metallic = float(m_val)
        self._init_pbr_lighting(opts)
        self._init_textures_and_wire(opts)
        if opts:
            unknown = ", ".join(sorted(opts))
            raise TypeError(f"GL3DMaterial() got unexpected keyword argument(s): {unknown}")

    def _init_pbr_lighting(self, opts: dict) -> None:
        """Internal helper to init pbr lighting."""
        self.ambient = float(opts.pop("ambient", 0.22))
        self.specular_strength = float(opts.pop("specular_strength", 0.80))
        self.shininess = float(opts.pop("shininess", 32.0))
        self.rim_strength = float(opts.pop("rim_strength", 0.40))
        self.rim_color = opts.pop("rim_color", (0.9, 0.95, 1.0))
        self.env_strength = float(opts.pop("env_strength", 0.50))
        self.wrap_diffuse = float(opts.pop("wrap_diffuse", 0.25))
        self.sss_strength = float(opts.pop("sss_strength", 0.0))
        self.clearcoat = float(opts.pop("clearcoat", 0.0))
        self.clearcoat_roughness = float(opts.pop("clearcoat_roughness", 0.14))
        emissive = opts.pop("emissive", (0.0, 0.0, 0.0))
        self.emissive = tuple(float(c) for c in emissive[:3])
        self.emissive_strength = float(opts.pop("emissive_strength", 0.0))
        # Studio Cloth Lookdev (Phase 87 — Charlie micro-fiber sheen & procedural weave micro-normals)
        self.sheen_strength = float(opts.pop("sheen_strength", 0.0))
        self.sheen_roughness = float(opts.pop("sheen_roughness", 0.56))
        sheen_tint = opts.pop("sheen_tint", (1.0, 0.99, 0.98))
        self.sheen_tint = tuple(float(c) for c in sheen_tint[:3])
        self.weave_scale = float(opts.pop("weave_scale", 110.0))
        self.weave_strength = float(opts.pop("weave_strength", 0.0))
        self.weave_type = int(opts.pop("weave_type", 0))

    def _init_textures_and_wire(self, opts: dict) -> None:
        """Internal helper to init textures and wire."""
        self.albedo_texture = opts.pop("albedo_texture", None)
        self.normal_texture = opts.pop("normal_texture", None)
        self.normal_scale = float(opts.pop("normal_scale", 1.0))
        self.roughness_texture = opts.pop("roughness_texture", None)
        self.metallic_texture = opts.pop("metallic_texture", None)
        self.metallic_roughness_texture = opts.pop("metallic_roughness_texture", None)
        self.cast_shadows = bool(opts.pop("cast_shadows", True))
        self.receive_shadows = bool(opts.pop("receive_shadows", True))
        for tex_attr, src_attr in _MATERIAL_TEX_SLOTS:
            setattr(self, tex_attr, None)
            setattr(self, src_attr, None)

        self.shading_mode = str(opts.pop("shading_mode", "pbr")).lower()
        self.cull_backfaces = bool(opts.pop("cull_backfaces", False))
        wire_color = opts.pop("wire_color", (1.0, 1.0, 1.0, 0.85))
        self.show_faces = bool(opts.pop("show_faces", True))
        self.show_wireframe = bool(opts.pop("show_wireframe", False))
        self.wire_color = wire_color
        self.base_wire_alpha = float(wire_color[3]) if (wire_color is not None and len(wire_color) > 3) else 0.85
        self.wire_depth_bias = float(opts.pop("wire_depth_bias", 0.0))
        self.wire_width = float(opts.pop("wire_width", 1.5))
        self.show_back_wireframe = bool(opts.pop("show_back_wireframe", True))
        self.back_wire_alpha = float(opts.pop("back_wire_alpha", 0.35))
        raw_cap = opts.pop("corner_caps", False)
        self.corner_caps = "square" if (isinstance(raw_cap, str) and raw_cap.lower() == "square") else bool(raw_cap)
        self.corner_cap_size = opts.pop("corner_cap_size", None)

    def clone(self) -> "GL3DMaterial":
        """Returns a deep copy of this 3D material configuration."""
        return GL3DMaterial(
            color=self.color, ambient=self.ambient, specular_strength=self.specular_strength,
            shininess=self.shininess, rim_strength=self.rim_strength, rim_color=self.rim_color,
            opacity=self.opacity, base_opacity=self.base_opacity, roughness=self.roughness,
            metallic=self.metallic, env_strength=self.env_strength, wrap_diffuse=self.wrap_diffuse,
            sss_strength=self.sss_strength, clearcoat=self.clearcoat, clearcoat_roughness=self.clearcoat_roughness,
            emissive=self.emissive, emissive_strength=self.emissive_strength,
            sheen_strength=self.sheen_strength, sheen_roughness=self.sheen_roughness,
            sheen_tint=self.sheen_tint, weave_scale=self.weave_scale,
            weave_strength=self.weave_strength, weave_type=self.weave_type,
            albedo_texture=self.albedo_texture, normal_texture=self.normal_texture,
            normal_scale=self.normal_scale, roughness_texture=self.roughness_texture,
            metallic_texture=self.metallic_texture, metallic_roughness_texture=self.metallic_roughness_texture,
            cast_shadows=self.cast_shadows, receive_shadows=self.receive_shadows,
            show_faces=self.show_faces, show_wireframe=self.show_wireframe,
            wire_color=self.wire_color, wire_depth_bias=self.wire_depth_bias, wire_width=self.wire_width,
            show_back_wireframe=self.show_back_wireframe, back_wire_alpha=self.back_wire_alpha,
            corner_caps=self.corner_caps, corner_cap_size=self.corner_cap_size,
            shading_mode=self.shading_mode,
            cull_backfaces=self.cull_backfaces,
        )

    def release(self) -> None:
        """Releases uploaded GPU texture handles associated with this material."""
        if not any(getattr(self, tex_attr, None) is not None for tex_attr, _ in _MATERIAL_TEX_SLOTS):
            return
        with shared_gl_context():
            for tex_attr, src_attr in _MATERIAL_TEX_SLOTS:
                tex = getattr(self, tex_attr, None)
                if tex is not None:
                    try:
                        tex.release()
                    except _GL_RELEASE_ERRS:
                        tex = None
                    setattr(self, tex_attr, None)
                    setattr(self, src_attr, None)

    def __repr__(self) -> str:
        """Return developer string representation."""
        return (
            f"GL3DMaterial(color={self.color}, metallic={self.metallic:.2f}, "
            f"roughness={self.roughness:.2f}, opacity={self.opacity:.2f}, "
            f"faces={self.show_faces}, wire={self.show_wireframe})"
        )

    @classmethod
    def realistic(
        cls,
        color: Tuple[int, int, int] = (80, 180, 255),
        metallic: float = 0.08,
        roughness: float = 0.30,
        specular: float = 0.85,
        env: float = 0.55,
    ) -> "GL3DMaterial":
        """Realistic."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.22, specular_strength=specular, roughness=roughness,
            metallic=metallic, env_strength=env, wrap_diffuse=0.25, rim_strength=0.35,
            rim_color=(min(1.0, r * 1.3), min(1.0, g * 1.3), min(1.0, b * 1.3)),
            show_faces=True, show_wireframe=False,
        )

    @classmethod
    def metallic(
        cls, color: Tuple[int, int, int] = (220, 230, 250), roughness: float = 0.18, env: float = 0.85
    ) -> "GL3DMaterial":
        """Metallic."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.15, specular_strength=1.0, roughness=roughness,
            metallic=0.95, env_strength=env, wrap_diffuse=0.0, rim_strength=0.45,
            rim_color=(1.0, 1.0, 1.0), show_faces=True, show_wireframe=False,
        )

    @classmethod
    def gold(cls, roughness: float = 0.16) -> "GL3DMaterial":
        """Creates a brushed gold metallic PBR material preset."""
        return cls.metallic(color=(255, 215, 60), roughness=roughness, env=0.90)

    @classmethod
    def chrome(cls, roughness: float = 0.10) -> "GL3DMaterial":
        """Creates a polished chrome metallic PBR material preset."""
        return cls.metallic(color=(235, 240, 250), roughness=roughness, env=0.95)

    @classmethod
    def copper(cls, roughness: float = 0.20) -> "GL3DMaterial":
        """Creates a warm copper metallic PBR material preset."""
        return cls.metallic(color=(255, 140, 100), roughness=roughness, env=0.85)

    @classmethod
    def ceramic(cls, color: Tuple[int, int, int] = (245, 245, 250), roughness: float = 0.22) -> "GL3DMaterial":
        """Creates a smooth glazed ceramic dielectric material preset."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.25, specular_strength=0.90, roughness=roughness,
            metallic=0.02, env_strength=0.45, wrap_diffuse=0.35, rim_strength=0.30,
            rim_color=(1.0, 1.0, 1.0), show_faces=True, show_wireframe=False,
        )

    @classmethod
    def matte(cls, color: Tuple[int, int, int] = (180, 190, 205), roughness: float = 0.70) -> "GL3DMaterial":
        """Creates a low-specular matte diffuse material preset."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.30, specular_strength=0.20, roughness=roughness,
            metallic=0.0, env_strength=0.15, wrap_diffuse=0.40, rim_strength=0.25,
            rim_color=(min(1.0, r * 1.2), min(1.0, g * 1.2), min(1.0, b * 1.2)),
            show_faces=True, show_wireframe=False,
        )

    @classmethod
    def glass(
        cls, color: Tuple[int, int, int] = (160, 220, 255), opacity: float = 0.55, roughness: float = 0.08
    ) -> "GL3DMaterial":
        """Creates a translucent optical glass material preset."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, opacity), ambient=0.28, specular_strength=1.0, roughness=roughness,
            metallic=0.04, env_strength=0.90, wrap_diffuse=0.25, rim_strength=1.0,
            rim_color=(1.0, 1.0, 1.0), opacity=opacity, show_faces=True, show_wireframe=True,
            wire_color=(min(1.0, r * 1.3), min(1.0, g * 1.3), min(1.0, b * 1.3), 0.35),
            wire_width=1.0, show_back_wireframe=True, back_wire_alpha=0.20,
        )

    @classmethod
    def neon(
        cls,
        color: Tuple[int, int, int] = (0, 229, 255),
        specular: float = 0.85,
        rim: float = 0.80,
        emissive_strength: float = 0.65,
    ) -> "GL3DMaterial":
        """Creates an emissive neon glow material preset."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.35, specular_strength=specular, roughness=0.25,
            metallic=0.08, env_strength=0.45, wrap_diffuse=0.30, rim_strength=rim,
            rim_color=(r, g, b), emissive=(r, g, b), emissive_strength=emissive_strength,
            show_faces=True, show_wireframe=True,
            wire_color=(min(1.0, r * 1.4), min(1.0, g * 1.4), min(1.0, b * 1.4), 0.9),
        )

    @classmethod
    def wireframe_only(cls, color: Tuple[int, int, int] = (0, 229, 255)) -> "GL3DMaterial":
        """Wireframe only."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(show_faces=False, show_wireframe=True, wire_color=(r, g, b, 1.0))

    @classmethod
    def living_myocardium(cls, color: Tuple[int, int, int] = (219, 56, 66)) -> "GL3DMaterial":
        """Living myocardium."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.24, specular_strength=0.92, shininess=38.0,
            roughness=0.26, metallic=0.02, env_strength=0.55, wrap_diffuse=0.38,
            sss_strength=0.65, clearcoat=0.72, clearcoat_roughness=0.10, rim_strength=0.45,
            rim_color=(min(1.0, r * 1.3), min(1.0, g * 1.3), min(1.0, b * 1.3)),
            show_faces=True, show_wireframe=False,
        )

    @classmethod
    def cerebral_cortex(cls, color: Tuple[int, int, int] = (224, 188, 194)) -> "GL3DMaterial":
        """Cerebral cortex."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.28, specular_strength=0.75, shininess=24.0,
            roughness=0.34, metallic=0.01, env_strength=0.40, wrap_diffuse=0.44,
            sss_strength=0.60, clearcoat=0.60, clearcoat_roughness=0.12, rim_strength=0.48,
            rim_color=(0.90, 0.92, 1.0), show_faces=True, show_wireframe=False,
        )

    @classmethod
    def cortical_bone(cls, color: Tuple[int, int, int] = (240, 232, 214)) -> "GL3DMaterial":
        """Cortical bone."""
        r, g, b = [c / 255.0 for c in color[:3]]
        return cls(
            color=(r, g, b, 1.0), ambient=0.26, specular_strength=0.60, shininess=28.0,
            roughness=0.44, metallic=0.0, env_strength=0.30, wrap_diffuse=0.25,
            clearcoat=0.20, clearcoat_roughness=0.18, rim_strength=0.32,
            rim_color=(1.0, 0.98, 0.92), show_faces=True, show_wireframe=False,
        )


__all__ = ["GL3DMaterial"]
