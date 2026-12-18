"""
Engine Shaders Subsystem
Provides ModernGL GPU post-processing shaders, hardware 2D shader acceleration, and OpenGL context management.
"""

from engine.core.window import register_shader_hooks

from .postprocessing import (
    PostProcessingConfig,
    CinematicPostProcessor,
    is_moderngl_available,
    get_shared_moderngl_context,
    make_shared_context_current,
    release_shared_context,
    shared_gl_context,
    _GL_CONTEXT_LOCK,
    set_window_gl_sharing,
    get_hardware_render_info,
)

from ._pp_context import is_shared_gl_thread_safe
register_shader_hooks(
    _GL_CONTEXT_LOCK,
    set_window_gl_sharing,
    make_shared_context_current,
    shared_gl_context,
    is_shared_gl_thread_safe,
    release_shared_context,
)
from .gl2d import (
    GL2DRenderer,
    get_shared_gl2d_renderer,
)
from .grain import (
    GRAIN_PRESETS,
    generate_blue_noise_matrix,
    get_blue_noise_tile,
    draw_film_grain,
    apply_film_grain,
    apply_gradient_debanding,
)
from .dof import (
    calculate_coc,
    DOFConfig,
    apply_depth_of_field,
    apply_bokeh_blur,
)

__all__ = [
    "PostProcessingConfig",
    "CinematicPostProcessor",
    "is_moderngl_available",
    "get_shared_moderngl_context",
    "make_shared_context_current",
    "release_shared_context",
    "set_window_gl_sharing",
    "shared_gl_context",
    "_GL_CONTEXT_LOCK",
    "get_hardware_render_info",
    "GL2DRenderer",
    "get_shared_gl2d_renderer",
    "GRAIN_PRESETS",
    "generate_blue_noise_matrix",
    "get_blue_noise_tile",
    "draw_film_grain",
    "apply_film_grain",
    "apply_gradient_debanding",
    "calculate_coc",
    "DOFConfig",
    "apply_depth_of_field",
    "apply_bokeh_blur",
]
