"""
OpenGL 3.3 Core GLSL Shader Sources for the 3D Hardware Pipeline.
"""

from ._gl_shaders_solid import (
    _GL3D_SHADOW_FRAG_SRC,
    _GL3D_SHADOW_VERT_SRC,
    _GL3D_SOLID_FRAG_SRC,
    _GL3D_SOLID_VERT_SRC,
)

_GL3D_WIRE_VERT_SRC = """
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform vec3 u_camera_pos;
uniform float u_depth_bias;
uniform int u_cull_back_edges;

in vec3 in_position;
in vec4 in_wire_color;
in vec3 in_normal_a;
in vec3 in_normal_b;

out vec4 v_wire_color;
out vec3 v_world_pos;

void main() {
    v_wire_color = in_wire_color;
    vec4 world_p = u_model * vec4(in_position, 1.0);
    v_world_pos = world_p.xyz;

    // GPU Backface Edge Culling: If both adjacent faces face away from camera, discard edge
    if (u_cull_back_edges != 0 && (dot(in_normal_a, in_normal_a) > 0.1 || dot(in_normal_b, in_normal_b) > 0.1)) {
        vec3 V = normalize(u_camera_pos - world_p.xyz);
        vec3 na = normalize(u_normal_mat * in_normal_a);
        vec3 nb = normalize(u_normal_mat * in_normal_b);
        float dot_a = (dot(in_normal_a, in_normal_a) > 0.1) ? dot(na, V) : -1.0;
        float dot_b = (dot(in_normal_b, in_normal_b) > 0.1) ? dot(nb, V) : -1.0;
        if (dot_a <= 0.001 && dot_b <= 0.001) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    }

    vec4 p = u_mvp * vec4(in_position, 1.0);
    p.z -= u_depth_bias * p.w;
    gl_Position = p;
}
"""

_GL3D_WIRE_FRAG_SRC = """
#version 330 core
uniform vec4 u_wire_color;
uniform int u_use_attr_color;
uniform int u_target_bgra;
uniform vec3 u_camera_pos;
uniform int u_fog_enabled;
uniform vec3 u_fog_color;
uniform float u_fog_density;
uniform float u_fog_start;

in vec4 v_wire_color;
in vec3 v_world_pos;
out vec4 fragColor;

void main() {
    vec4 col = (u_use_attr_color != 0) ? vec4(v_wire_color.rgb, v_wire_color.a * u_wire_color.a) : u_wire_color;
    if (u_fog_enabled != 0) {
        float view_dist = length(u_camera_pos - v_world_pos);
        float fog_d = max(0.0, view_dist - u_fog_start);
        float fog_f = clamp(1.0 - exp(-fog_d * u_fog_density), 0.0, 0.92);
        col.rgb = mix(col.rgb, clamp(u_fog_color, 0.0, 1.0), fog_f);
        col.a *= mix(1.0, 0.35, fog_f);
    }
    if (u_target_bgra != 0) {
        fragColor = vec4(col.b, col.g, col.r, col.a);
    } else {
        fragColor = col;
    }
}
"""

_GL3D_POINT_VERT_SRC = """
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform vec3 u_camera_pos;
uniform float u_depth_bias;
uniform float u_point_size;
uniform int u_cull_back_edges;

in vec3 in_position;
in vec4 in_wire_color;
in vec3 in_normal_a;
in vec3 in_normal_b;

out vec4 v_point_color;

void main() {
    v_point_color = in_wire_color;

    if (u_cull_back_edges != 0 && (dot(in_normal_a, in_normal_a) > 0.1 || dot(in_normal_b, in_normal_b) > 0.1)) {
        vec4 world_p = u_model * vec4(in_position, 1.0);
        vec3 V = normalize(u_camera_pos - world_p.xyz);
        vec3 na = normalize(u_normal_mat * in_normal_a);
        vec3 nb = normalize(u_normal_mat * in_normal_b);
        float dot_a = (dot(in_normal_a, in_normal_a) > 0.1) ? dot(na, V) : -1.0;
        float dot_b = (dot(in_normal_b, in_normal_b) > 0.1) ? dot(nb, V) : -1.0;
        if (dot_a <= 0.001 && dot_b <= 0.001) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    }

    vec4 p = u_mvp * vec4(in_position, 1.0);
    p.z -= u_depth_bias * p.w;
    gl_Position = p;
    gl_PointSize = u_point_size;
}
"""

_GL3D_POINT_FRAG_SRC = """
#version 330 core
uniform vec4 u_color;
uniform int u_use_attr_color;
uniform int u_target_bgra;
uniform int u_cap_shape;

in vec4 v_point_color;
out vec4 fragColor;

void main() {
    vec2 coord = gl_PointCoord - vec2(0.5);
    float d2 = dot(coord, coord);
    if (u_cap_shape == 0) {
        if (d2 > 0.25) {
            discard;
        }
    }
    float dist = sqrt(d2);
    float delta = fwidth(dist);
    float alpha = (u_cap_shape == 0) ? (1.0 - smoothstep(0.5 - max(1e-4, delta * 0.75), 0.5, dist)) : 1.0;
    vec4 baseCol = (u_use_attr_color != 0) ? vec4(v_point_color.rgb, v_point_color.a * u_color.a) : u_color;
    vec4 col = vec4(baseCol.rgb, baseCol.a * alpha);
    if (u_target_bgra != 0) {
        fragColor = vec4(col.b, col.g, col.r, col.a);
    } else {
        fragColor = col;
    }
}
"""


_GL3D_DOF_VERT_SRC = """
#version 330 core
in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_GL3D_DOF_FRAG_SRC = """
#version 330 core
uniform sampler2D u_color_tex;
uniform sampler2D u_depth_tex;
uniform vec2 u_resolution;
uniform float u_near;
uniform float u_far;
uniform int u_is_ortho;
uniform float u_focus_dist;
uniform float u_focal_range;
uniform float u_falloff_range;
uniform float u_max_blur;
uniform float u_bokeh_boost;
uniform int u_aperture_blades;

in vec2 v_uv;
out vec4 fragColor;

float linearize_depth(float d) {
    if (u_is_ortho != 0) {
        return mix(u_near, u_far, d);
    }
    float z_ndc = d * 2.0 - 1.0;
    return (2.0 * u_near * u_far) / max(1e-4, u_far + u_near - z_ndc * (u_far - u_near));
}

float compute_coc(float depth_raw) {
    if (depth_raw >= 0.9999) {
        return 0.0;
    }
    float z_eye = linearize_depth(depth_raw);
    float dist = abs(z_eye - u_focus_dist);
    float norm_coc = clamp((dist - u_focal_range * 0.5) / max(1.0, u_falloff_range), 0.0, 1.0);
    return norm_coc * u_max_blur;
}

void main() {
    vec4 center_col = texture(u_color_tex, v_uv);
    float center_depth = texture(u_depth_tex, v_uv).r;
    float center_coc = compute_coc(center_depth);

    vec2 px_step = 1.0 / max(u_resolution, vec2(1.0));
    float max_search = u_max_blur;
    if (max_search <= 0.5) {
        fragColor = center_col;
        return;
    }

    // Gather radius: keep sharp in-focus geometry tack-sharp; allow out-of-focus silhouette bleed into empty sky
    if (center_depth < 0.9999 && center_coc <= 0.6) {
        fragColor = center_col;
        return;
    }
    float gather_r = center_coc;
    if (center_depth >= 0.9999) {
        float probe = max_search * 0.65;
        float max_nb = 0.0;
        for (int p = 0; p < 4; ++p) {
            float ang = float(p) * 1.5707963;
            vec2 off = vec2(cos(ang), sin(ang)) * probe * px_step;
            max_nb = max(max_nb, compute_coc(texture(u_depth_tex, v_uv + off).r));
        }
        gather_r = max_nb;
    }
    if (gather_r <= 0.8) {
        fragColor = center_col;
        return;
    }

    const int SAMPLES = 28;
    const float GOLDEN_ANGLE = 2.39996323;
    vec4 acc = center_col;
    float total_w = 1.0;

    for (int i = 0; i < SAMPLES; ++i) {
        float r_norm = sqrt((float(i) + 0.5) / float(SAMPLES));
        float theta = float(i) * GOLDEN_ANGLE;
        if (u_aperture_blades >= 5 && u_aperture_blades <= 8) {
            float sector = 6.2831853 / float(u_aperture_blades);
            float half_s = sector * 0.5;
            float rem = mod(theta, sector) - half_s;
            r_norm *= cos(half_s) / max(0.2, cos(rem));
        }
        vec2 offset = vec2(r_norm * cos(theta), r_norm * sin(theta)) * gather_r * px_step;
        vec2 s_uv = clamp(v_uv + offset, vec2(0.0), vec2(1.0));
        vec4 s_col = texture(u_color_tex, s_uv);
        float s_depth = texture(u_depth_tex, s_uv).r;
        float s_coc = compute_coc(s_depth);

        // Foreground-protect & silhouette weight: sharp background shouldn't bleed over sharp foreground
        float dist_px = r_norm * gather_r;
        float cover_w = (s_depth < center_depth) ? smoothstep(0.0, max(1.0, s_coc), s_coc - dist_px * 0.35 + 1.0) : 1.0;
        if (center_depth < 0.9999 && s_depth >= 0.9999) {
            cover_w *= clamp(center_coc / max(1.0, max_search), 0.15, 1.0);
        }
        float s_lum = dot(s_col.rgb, vec3(0.2126, 0.7152, 0.0722));
        float bokeh_w = 1.0 + pow(max(0.0, s_lum - 0.62), 2.0) * max(0.0, u_bokeh_boost - 1.0) * 3.5;
        float w = max(0.02, cover_w * bokeh_w);
        acc += s_col * w;
        total_w += w;
    }

    fragColor = clamp(acc / total_w, 0.0, 1.0);
}
"""

_GL3D_CONTACT_VERT_SRC = """
#version 330 core
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_vp;
uniform vec3 u_plane_center;
uniform float u_plane_half_size;

in vec2 in_xz;

out vec3 v_world_pos;
out vec4 v_shadow_coord;

void main() {
    vec3 wp = vec3(
        u_plane_center.x + in_xz.x * u_plane_half_size,
        u_plane_center.y,
        u_plane_center.z + in_xz.y * u_plane_half_size
    );
    v_world_pos = wp;
    v_shadow_coord = u_light_vp * vec4(wp, 1.0);
    gl_Position = u_proj * u_view * vec4(wp, 1.0);
}
"""

_GL3D_CONTACT_FRAG_SRC = """
#version 330 core
uniform float u_ground_y;
uniform float u_contact_alpha;
uniform int u_caster_count;
uniform vec4 u_casters[8];     // xyz = center, w = radius
uniform int u_use_shadows;
uniform sampler2D u_shadow_tex;
uniform float u_shadow_bias;
uniform vec3 u_plane_center;
uniform float u_plane_half_size;

in vec3 v_world_pos;
in vec4 v_shadow_coord;
out vec4 fragColor;

void main() {
    float ao = 0.0;
    int cnt = min(u_caster_count, 8);
    for (int i = 0; i < cnt; ++i) {
        vec3 c = u_casters[i].xyz;
        float rad = max(12.0, u_casters[i].w);
        float h = max(0.0, c.y - u_ground_y);
        float dxz = length(v_world_pos.xz - c.xz);
        float spread = rad * (1.05 + 0.004 * h);
        float falloff = exp(-(dxz * dxz) / max(1.0, spread * spread)) * exp(-h / max(120.0, rad * 3.2));
        ao = max(ao, falloff);
    }

    float dir_sh = 0.0;
    if (u_use_shadows != 0) {
        vec3 projCoords = v_shadow_coord.xyz / max(v_shadow_coord.w, 1e-5);
        vec3 uvz = projCoords * 0.5 + 0.5;
        if (uvz.z <= 1.0 && uvz.x >= 0.0 && uvz.x <= 1.0 && uvz.y >= 0.0 && uvz.y <= 1.0) {
            vec2 texelSize = 1.0 / vec2(textureSize(u_shadow_tex, 0));
            float sh = 0.0;
            for (int x = -1; x <= 1; ++x) {
                for (int y = -1; y <= 1; ++y) {
                    float pcf = texture(u_shadow_tex, uvz.xy + vec2(x, y) * texelSize).r;
                    sh += ((uvz.z - max(0.001, u_shadow_bias)) > pcf) ? 1.0 : 0.0;
                }
            }
            dir_sh = (sh / 9.0) * 0.72;
        }
    }

    float edge_d = max(abs(v_world_pos.x - u_plane_center.x), abs(v_world_pos.z - u_plane_center.z)) / max(1.0, u_plane_half_size);
    float edge_fade = 1.0 - smoothstep(0.65, 1.0, edge_d);
    float alpha = clamp(max(ao * 0.85, dir_sh) * u_contact_alpha * edge_fade, 0.0, 0.85);
    fragColor = vec4(0.0, 0.0, 0.0, alpha);
}
"""

__all__ = [
    "_GL3D_CONTACT_FRAG_SRC",
    "_GL3D_CONTACT_VERT_SRC",
    "_GL3D_DOF_FRAG_SRC",
    "_GL3D_DOF_VERT_SRC",
    "_GL3D_SHADOW_VERT_SRC",
    "_GL3D_SHADOW_FRAG_SRC",
    "_GL3D_SOLID_VERT_SRC",
    "_GL3D_SOLID_FRAG_SRC",
    "_GL3D_WIRE_VERT_SRC",
    "_GL3D_WIRE_FRAG_SRC",
    "_GL3D_POINT_VERT_SRC",
    "_GL3D_POINT_FRAG_SRC",
]
