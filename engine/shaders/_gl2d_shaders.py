"""GLSL 330 core shader sources for 2D SDF primitives and MSAA triangle meshes."""

__all__ = [
    "_GL2D_MESH_FRAG_SRC",
    "_GL2D_MESH_VERT_SRC",
    "_GL2D_SDF_FRAG_SRC",
    "_GL2D_SDF_VERT_SRC",
]

_GL2D_SDF_VERT_SRC = """#version 330
in vec2 in_vert;
out vec2 v_pos;
uniform vec2 u_half_res;

void main() {
    v_pos = in_vert * u_half_res;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_GL2D_SDF_FRAG_SRC = """#version 330
in vec2 v_pos;
out vec4 fragColor;

// Shape Type: 0=Circle, 1=RoundRect/Rect, 2=Ring/Annulus, 3=Arc, 4=Ellipse, 5=GlowDot, 6=ExteriorBloom
uniform int u_type;
uniform vec4 u_geom;          // type 0: (r,0,0,0); type 1: (w, h, corner_r, 0); type 2: (r_in, r_out, 0, 0); type 3: (r, 0, 0, 0); type 4: (a, b, 0, 0)
uniform vec2 u_sweep;         // (start_rad, sweep_rad)
uniform float u_rot;          // rotation in radians

uniform vec4 u_fill_col;
uniform vec4 u_stroke_col;
uniform float u_stroke_w;

uniform vec4 u_bg_stroke_col;
uniform float u_bg_stroke_w;

uniform int u_has_gradient;
uniform vec4 u_grad_col1;
uniform vec4 u_grad_col2;
uniform float u_grad_angle;
uniform float u_grad_len;

uniform float u_sheen_factor;
uniform vec2 u_sheen_dir;

float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float sdEllipse(vec2 p, vec2 ab) {
    // High-precision smooth approximation
    vec2 ab_safe = max(ab, vec2(1e-4));
    vec2 p_norm = p / ab_safe;
    float d = length(p_norm) - 1.0;
    return d * min(ab_safe.x, ab_safe.y);
}

void main() {
    // 1. Coordinate Rotation (exact analytic rotation)
    float c = cos(-u_rot);
    float s = sin(-u_rot);
    vec2 p = vec2(c * v_pos.x - s * v_pos.y, s * v_pos.x + c * v_pos.y);

    float d = 0.0;
    float dist_for_stroke = 0.0;
    bool is_stroke_only = false;

    if (u_type == 0) { // Circle
        d = length(p) - u_geom.x;
        dist_for_stroke = abs(d);
    } else if (u_type == 1) { // RoundRect / Rect
        d = sdRoundRect(p, u_geom.xy * 0.5, u_geom.z);
        dist_for_stroke = abs(d);
    } else if (u_type == 2) { // Ring / Annulus
        float r_in = u_geom.x;
        float r_out = u_geom.y;
        float r_mid = (r_in + r_out) * 0.5;
        float ring_w = (r_out - r_in);
        d = abs(length(p) - r_mid) - ring_w * 0.5;
        dist_for_stroke = abs(d);
    } else if (u_type == 3) { // Arc
        float r = u_geom.x;
        d = abs(length(p) - r);
        dist_for_stroke = d;
        is_stroke_only = true;
    } else if (u_type == 4) { // Ellipse
        d = sdEllipse(p, u_geom.xy);
        dist_for_stroke = abs(d);
    } else if (u_type == 5) { // Glow Dot (Analytic Circular Optical Halo + Crisp White Core)
        float len_p = length(p);
        float r_core = u_geom.x;
        float r_halo = u_geom.y;

        float core_t = smoothstep(0.5, -0.5, len_p - r_core);
        float halo_t = clamp((len_p - r_core) / max(1.0, r_halo - r_core), 0.0, 1.0);
        float halo_falloff = pow(1.0 - halo_t, 2.2);

        vec3 core_col = vec3(1.0, 1.0, 1.0);
        vec3 halo_col = u_stroke_col.rgb;

        vec3 final_rgb = mix(halo_col, core_col, core_t);
        float final_a = (core_t + (1.0 - core_t) * halo_falloff * 0.85) * u_fill_col.a;

        if (len_p >= r_halo || final_a <= 1e-5) {
            fragColor = vec4(0.0);
        } else {
            fragColor = vec4(final_rgb.b * final_a, final_rgb.g * final_a, final_rgb.r * final_a, final_a);
        }
        return;
    } else if (u_type == 6) { // Analytic Exterior Fuzzy Bloom / Glow (Strictly Outside d > 0)
        float d_shape = 0.0;
        if (u_geom.y <= 0.0) {
            d_shape = length(p) - u_geom.x;
        } else {
            d_shape = sdRoundRect(p, u_geom.xy * 0.5, u_geom.z);
        }
        float glow_radius = u_stroke_w;
        if (glow_radius <= 0.0) glow_radius = max(1.0, u_geom.w);

        if (d_shape <= 0.0 || glow_radius <= 0.0) {
            fragColor = vec4(0.0);
            return;
        }

        float t = clamp(d_shape / max(1.0, glow_radius), 0.0, 1.0);
        if (t >= 1.0) {
            fragColor = vec4(0.0);
            return;
        }

        float edge_step = smoothstep(0.0, 1.0, d_shape);
        float falloff = (0.50 * exp(-2.8 * t) + 0.50 * pow(1.0 - t, 2.8)) * pow(1.0 - t, 1.2);
        float final_alpha = edge_step * falloff * u_stroke_col.a;
        if (final_alpha <= 1e-5) {
            fragColor = vec4(0.0);
        } else {
            fragColor = vec4(u_stroke_col.b * final_alpha, u_stroke_col.g * final_alpha, u_stroke_col.r * final_alpha, final_alpha);
        }
        return;
    }

    // 2. Angular Sweep Masking (progress reveal for arcs, circles, rings)
    float sweep_mask = 1.0;
    if (abs(u_sweep.y) < 6.28318) {
        float r_len = length(p);
        if (r_len < 1.0) {
            sweep_mask = 1.0;
        } else {
            float ang = atan(-p.y, p.x);
            float span = abs(u_sweep.y);
            float diff = u_sweep.y >= 0.0 ? mod(ang - u_sweep.x + 6.2831853, 6.2831853)
                                          : mod(u_sweep.x - ang + 6.2831853, 6.2831853);
            float aa_ang = max(1e-4, 1.0 / max(1.0, r_len));
            sweep_mask = clamp((span - diff) / aa_ang, 0.0, 1.0);
        }
    }

    // 4. Color Evaluation: Flat vs Linear Gradient
    vec4 fill_col = u_fill_col;
    if (u_has_gradient != 0) {
        vec2 g_dir = vec2(cos(u_grad_angle), sin(u_grad_angle));
        float t = clamp(dot(p, g_dir) / max(1.0, u_grad_len) + 0.5, 0.0, 1.0);
        fill_col = mix(u_grad_col1, u_grad_col2, t);
    }

    // Optional Sheen
    if (u_sheen_factor > 0.0) {
        float sheen = clamp(dot(normalize(p + 1e-4), normalize(u_sheen_dir)), 0.0, 1.0);
        fill_col.rgb += vec3(sheen * u_sheen_factor * 0.4);
    }

    // 5. Alpha Components
    float eff_stroke_w = (u_stroke_w > 0.0) ? max(1.8, u_stroke_w) : 0.0;
    float fill_d = d;
    float fill_alpha = is_stroke_only ? 0.0 : smoothstep(0.5, -0.5, fill_d) * fill_col.a * sweep_mask;

    float stroke_alpha = 0.0;
    if (eff_stroke_w > 0.0 && u_stroke_col.a > 0.0) {
        float stroke_d = dist_for_stroke - eff_stroke_w * 0.5;
        stroke_alpha = smoothstep(0.5, -0.5, stroke_d) * u_stroke_col.a * sweep_mask;
    }

    float bg_alpha = 0.0;
    if (u_bg_stroke_w > 0.0 && u_bg_stroke_col.a > 0.0) {
        float bg_d = dist_for_stroke - (u_stroke_w * 0.5 + u_bg_stroke_w);
        bg_alpha = smoothstep(0.5, -0.5, bg_d) * u_bg_stroke_col.a * sweep_mask;
    }

    // 6. Straight-Alpha Compositing in 32-bit Float (Background Stroke -> Fill -> Stroke)
    float total_a = bg_alpha;
    vec3 total_rgb = u_bg_stroke_col.rgb;

    if (fill_alpha > 0.0) {
        float a2 = fill_alpha + total_a * (1.0 - fill_alpha);
        if (a2 > 1e-5) {
            total_rgb = (fill_col.rgb * fill_alpha + total_rgb * total_a * (1.0 - fill_alpha)) / a2;
        }
        total_a = a2;
    }

    if (stroke_alpha > 0.0) {
        float a3 = stroke_alpha + total_a * (1.0 - stroke_alpha);
        if (a3 > 1e-5) {
            total_rgb = (u_stroke_col.rgb * stroke_alpha + total_rgb * total_a * (1.0 - stroke_alpha)) / a3;
        }
        total_a = a3;
    }

    if (total_a <= 1e-5) {
        fragColor = vec4(0.0);
    } else {
        fragColor = vec4(total_rgb.b * total_a, total_rgb.g * total_a, total_rgb.r * total_a, total_a);
    }
}
"""

_GL2D_MESH_VERT_SRC = """#version 330
in vec2 in_pos;
in vec4 in_col;
out vec4 v_col;
uniform vec2 u_half_res;

void main() {
    vec2 ndc = in_pos / u_half_res;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_col = in_col;
}
"""

_GL2D_MESH_FRAG_SRC = """#version 330
in vec4 v_col;
out vec4 fragColor;

void main() {
    fragColor = vec4(v_col.b * v_col.a, v_col.g * v_col.a, v_col.r * v_col.a, v_col.a);
}
"""
