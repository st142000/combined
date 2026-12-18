"""GLSL 330 core shader sources for the cinematic post-processing pipeline."""

__all__ = [
    "_BLOOM_DOWNSAMPLE_FRAG_SRC",
    "_BLOOM_UPSAMPLE_FRAG_SRC",
    "_BRIGHT_PASS_FRAG_SRC",
    "_COMPOSITE_FRAG_SRC",
    "_GAUSSIAN_BLUR_FRAG_SRC",
    "_QUAD_VERT_SRC",
]

_QUAD_VERT_SRC = """
#version 330 core
in vec2 in_vert;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_BRIGHT_PASS_FRAG_SRC = """
#version 330 core
uniform sampler2D u_texture;
uniform float u_threshold;
uniform float u_soft_knee;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec3 col = texture(u_texture, v_uv).rgb;
    float brightness = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float knee = max(1e-4, u_threshold * u_soft_knee);
    float soft = brightness - u_threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float contrib = max(soft, brightness - u_threshold) / max(brightness, 1e-4);
    vec3 bright = col * clamp(contrib, 0.0, 1.0);
    fragColor = vec4(bright, 1.0);
}
"""

_GAUSSIAN_BLUR_FRAG_SRC = """
#version 330 core
uniform sampler2D u_texture;
uniform vec2 u_direction;
in vec2 v_uv;
out vec4 fragColor;

const float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);

void main() {
    vec3 result = texture(u_texture, v_uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 offset = u_direction * float(i);
        result += texture(u_texture, v_uv + offset).rgb * weights[i];
        result += texture(u_texture, v_uv - offset).rgb * weights[i];
    }
    fragColor = vec4(result, 1.0);
}
"""

_BLOOM_DOWNSAMPLE_FRAG_SRC = """
#version 330 core
uniform sampler2D u_texture;
uniform vec2 u_texel_size;
uniform int u_is_first_pass;
uniform int u_selective;
uniform float u_threshold;
uniform float u_soft_knee;
in vec2 v_uv;
out vec4 fragColor;

vec3 srgb_to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((max(c, vec3(0.0)) + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, lessThanEqual(c, vec3(0.04045)));
}

vec3 sample_src(vec2 uv) {
    vec4 tex = texture(u_texture, clamp(uv, vec2(0.0), vec2(1.0)));
    if (u_is_first_pass == 0) {
        return tex.rgb;
    }
    vec3 col = srgb_to_linear(clamp(tex.rgb, 0.0, 1.0));
    if (u_selective == 1) {
        return col;
    }
    float brightness = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float thr = srgb_to_linear(vec3(u_threshold)).r;
    float knee = max(1e-4, thr * u_soft_knee);
    float soft = brightness - thr + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float contrib = max(soft, brightness - thr) / max(brightness, 1e-4);
    return col * clamp(contrib, 0.0, 1.0);
}

float karis_weight(vec3 col) {
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

void main() {
    vec2 dx = vec2(u_texel_size.x, 0.0);
    vec2 dy = vec2(0.0, u_texel_size.y);

    // 13-tap bilinear Jimenez downsample with Karis average on pass 0 to kill fireflies
    vec3 a = sample_src(v_uv - 2.0 * dx + 2.0 * dy);
    vec3 b = sample_src(v_uv            + 2.0 * dy);
    vec3 c = sample_src(v_uv + 2.0 * dx + 2.0 * dy);
    vec3 d = sample_src(v_uv - 2.0 * dx);
    vec3 e = sample_src(v_uv);
    vec3 f = sample_src(v_uv + 2.0 * dx);
    vec3 g = sample_src(v_uv - 2.0 * dx - 2.0 * dy);
    vec3 h = sample_src(v_uv            - 2.0 * dy);
    vec3 i = sample_src(v_uv + 2.0 * dx - 2.0 * dy);

    vec3 j = sample_src(v_uv - dx + dy);
    vec3 k = sample_src(v_uv + dx + dy);
    vec3 l = sample_src(v_uv - dx - dy);
    vec3 m = sample_src(v_uv + dx - dy);

    vec3 g0 = (a + b + d + e) * 0.25;
    vec3 g1 = (b + c + e + f) * 0.25;
    vec3 g2 = (d + e + g + h) * 0.25;
    vec3 g3 = (e + f + h + i) * 0.25;
    vec3 g4 = (j + k + l + m) * 0.25;

    vec3 downsample;
    if (u_is_first_pass == 1) {
        float w0 = karis_weight(g0) * 0.125;
        float w1 = karis_weight(g1) * 0.125;
        float w2 = karis_weight(g2) * 0.125;
        float w3 = karis_weight(g3) * 0.125;
        float w4 = karis_weight(g4) * 0.5;
        float wsum = max(1e-5, w0 + w1 + w2 + w3 + w4);
        downsample = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wsum;
    } else {
        downsample = g4 * 0.5 + (g0 + g1 + g2 + g3) * 0.125;
    }
    fragColor = vec4(max(downsample, vec3(0.0)), 1.0);
}
"""

_BLOOM_UPSAMPLE_FRAG_SRC = """
#version 330 core
uniform sampler2D u_texture;
uniform sampler2D u_higher_mip;
uniform vec2 u_texel_size;
uniform float u_filter_radius;
uniform float u_scatter;
uniform float u_halation;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec2 r = u_texel_size * u_filter_radius;
    vec3 a = texture(u_texture, v_uv + vec2(-r.x,  r.y)).rgb;
    vec3 b = texture(u_texture, v_uv + vec2( 0.0,  r.y)).rgb;
    vec3 c = texture(u_texture, v_uv + vec2( r.x,  r.y)).rgb;
    vec3 d = texture(u_texture, v_uv + vec2(-r.x,  0.0)).rgb;
    vec3 e = texture(u_texture, v_uv).rgb;
    vec3 f = texture(u_texture, v_uv + vec2( r.x,  0.0)).rgb;
    vec3 g = texture(u_texture, v_uv + vec2(-r.x, -r.y)).rgb;
    vec3 h = texture(u_texture, v_uv + vec2( 0.0, -r.y)).rgb;
    vec3 i = texture(u_texture, v_uv + vec2( r.x, -r.y)).rgb;

    // 3x3 tent filter upsample
    vec3 upsample = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    if (u_halation > 0.0001) {
        float lum = dot(upsample, vec3(0.2126, 0.7152, 0.0722));
        vec3 warm_hal = vec3(1.0, 0.28, 0.08) * lum * u_halation;
        upsample += warm_hal;
    }
    vec3 higher = texture(u_higher_mip, v_uv).rgb;
    vec3 merged = mix(higher, upsample + higher * 0.65, clamp(u_scatter, 0.0, 1.0));
    fragColor = vec4(merged, 1.0);
}
"""

_COMPOSITE_FRAG_SRC = """
#version 330 core
uniform sampler2D u_texture;
uniform sampler2D u_bloom_texture;
uniform sampler2D u_depth_texture;
uniform int u_use_depth_map;
uniform int u_enable_bloom;
uniform float u_bloom_intensity;
uniform float u_bloom_saturation;
uniform float u_chromatic_aberration;
uniform int u_enable_vignette;
uniform float u_vignette_intensity;
uniform float u_vignette_roundness;
uniform float u_exposure;
uniform float u_contrast;
uniform float u_saturation;
uniform int u_enable_aces;
uniform int u_aces_white_preserve;
uniform float u_film_grain;
uniform int u_enable_dof;
uniform float u_dof_focus;
uniform float u_dof_range;
uniform float u_dof_max_blur;
uniform float u_dof_angle;
uniform float u_dof_bokeh_boost;
uniform int u_dof_blades;
uniform float u_dir_blur;
uniform float u_dir_blur_angle;
uniform float u_radial_blur;
uniform vec2 u_radial_blur_center;
uniform int u_motion_blur_samples;
uniform float u_time;
uniform vec2 u_resolution;
uniform int u_split_wipe;
uniform float u_split_wipe_pos;
uniform int u_output_bgra;
uniform int u_preserve_alpha;
uniform vec2 u_ssaa_ratio;
uniform vec2 u_base_texel_size;

in vec2 v_uv;
out vec4 fragColor;

vec3 srgb_to_linear_c(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((max(c, vec3(0.0)) + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, lessThanEqual(c, vec3(0.04045)));
}

vec3 linear_to_srgb_c(vec3 c) {
    vec3 low = c * 12.92;
    vec3 high = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return clamp(mix(high, low, lessThanEqual(c, vec3(0.0031308))), 0.0, 1.0);
}

vec3 aces_film(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 aces_white_preserving(vec3 x_lin) {
    // Preserves SDR palette fidelity up to 0.72 linear while compressing HDR bloom/speculars filmically
    const float k = 0.72;
    vec3 over = max(x_lin - vec3(k), vec3(0.0));
    vec3 compressed = min(x_lin, vec3(k)) + (1.0 - k) * tanh(over / (1.0 - k));
    return clamp(compressed, 0.0, 1.0);
}

vec4 format_output(vec3 rgb, float alpha) {
    vec3 c = clamp(rgb, 0.0, 1.0);
    float a = (u_preserve_alpha == 1) ? clamp(alpha, 0.0, 1.0) : 1.0;
    vec3 out_c = (u_output_bgra == 1) ? c.bgr : c;
    return vec4(out_c * a, a);
}

vec4 sample_base(vec2 uv) {
    if (u_ssaa_ratio.x > 1.05 || u_ssaa_ratio.y > 1.05) {
        vec2 o = u_base_texel_size * (0.25 * u_ssaa_ratio);
        vec4 c0 = texture(u_texture, uv + vec2(-o.x, -o.y));
        vec4 c1 = texture(u_texture, uv + vec2( o.x, -o.y));
        vec4 c2 = texture(u_texture, uv + vec2(-o.x,  o.y));
        vec4 c3 = texture(u_texture, uv + vec2( o.x,  o.y));
        return 0.25 * (c0 + c1 + c2 + c3);
    }
    return texture(u_texture, uv);
}

void main() {
    vec4 center_tex = sample_base(v_uv);
    float base_alpha = center_tex.a;

    if (u_split_wipe == 1) {
        float border_dist = abs(v_uv.x - u_split_wipe_pos);
        if (border_dist < 0.0016) {
            fragColor = format_output(vec3(0.0, 0.95, 1.0), 1.0);
            return;
        } else if (v_uv.x < u_split_wipe_pos) {
            vec3 raw_rgb = (u_preserve_alpha == 1 && base_alpha > 1e-4) ? (center_tex.rgb / base_alpha) : center_tex.rgb;
            fragColor = format_output(raw_rgb, base_alpha);
            return;
        }
    }

    vec2 dir = v_uv - vec2(0.5);
    float dist = length(dir);
    vec3 base;
    if (u_chromatic_aberration > 0.0001) {
        vec2 ca_offset = dir * (dist * u_chromatic_aberration);
        float r = texture(u_texture, v_uv + ca_offset).r;
        float g = center_tex.g;
        float b = texture(u_texture, v_uv - ca_offset).b;
        base = vec3(r, g, b);
    } else {
        base = center_tex.rgb;
    }
    if (u_preserve_alpha == 1) {
        base = (base_alpha > 1e-4) ? (base / base_alpha) : vec3(0.0);
    }

    if (u_dir_blur > 0.25 || u_radial_blur > 0.001) {
        float mb_ang = radians(u_dir_blur_angle);
        vec2 vel = vec2(cos(mb_ang), sin(mb_ang)) * (u_dir_blur / max(u_resolution, vec2(1.0)));
        if (u_radial_blur > 0.001) {
            vel += (v_uv - u_radial_blur_center) * (u_radial_blur * 0.12);
        }
        int mb_n = clamp(u_motion_blur_samples, 4, 24);
        vec3 mb_acc = vec3(0.0);
        float mb_w = 0.0;
        for (int i = 0; i < 24; ++i) {
            if (i >= mb_n) {
                break;
            }
            float t_u = (float(i) / float(max(1, mb_n - 1))) - 0.5;
            float w = 1.0 - 0.65 * abs(t_u) * 2.0;
            vec2 s_uv = clamp(v_uv + vel * t_u, vec2(0.0), vec2(1.0));
            vec4 s_tex = texture(u_texture, s_uv);
            vec3 s_rgb = (u_preserve_alpha == 1 && s_tex.a > 1e-4) ? (s_tex.rgb / s_tex.a) : s_tex.rgb;
            mb_acc += s_rgb * w;
            mb_w += w;
        }
        if (mb_w > 1e-4) {
            base = mb_acc / mb_w;
        }
    }

    if (u_enable_dof == 1 && u_dof_max_blur > 0.5) {
        float rad_a = radians(u_dof_angle);
        vec2 rot_dir = vec2(sin(rad_a), cos(rad_a));
        float depth = (u_use_depth_map == 1) ? texture(u_depth_texture, v_uv).r : (dot(v_uv - vec2(0.5), rot_dir) + 0.5);
        float coc = clamp((abs(depth - u_dof_focus) - u_dof_range * 0.5) / max(0.01, 1.0 - u_dof_range), 0.0, 1.0) * u_dof_max_blur;
        if (coc > 0.5) {
            vec2 px = (coc / u_resolution);
            vec3 bokeh_acc = base;
            float total_w = 1.0;
            const int SAMPLES = 28;
            const float GOLDEN_ANGLE = 2.39996323;
            for (int i = 0; i < SAMPLES; i++) {
                float r = sqrt((float(i) + 0.5) / float(SAMPLES));
                float theta = float(i) * GOLDEN_ANGLE;
                if (u_dof_blades >= 5 && u_dof_blades <= 8) {
                    float sector = 6.2831853 / float(u_dof_blades);
                    float half_s = sector * 0.5;
                    float rem = mod(theta, sector) - half_s;
                    r *= cos(half_s) / max(0.2, cos(rem));
                }
                vec2 offset = vec2(r * cos(theta), r * sin(theta)) * px;
                vec2 s_uv = clamp(v_uv + offset, vec2(0.0), vec2(1.0));
                vec3 s_col = texture(u_texture, s_uv).rgb;
                float cover_w = 1.0;
                if (u_use_depth_map == 1) {
                    float s_depth = texture(u_depth_texture, s_uv).r;
                    float s_coc = clamp((abs(s_depth - u_dof_focus) - u_dof_range * 0.5) / max(0.01, 1.0 - u_dof_range), 0.0, 1.0) * u_dof_max_blur;
                    cover_w = (s_depth < depth) ? smoothstep(0.0, max(1.0, s_coc), s_coc + 1.0) : 1.0;
                }
                float s_lum = dot(s_col, vec3(0.2126, 0.7152, 0.0722));
                float w = max(0.02, cover_w * (1.0 + pow(max(0.0, s_lum - 0.65), 2.0) * u_dof_bokeh_boost * 3.5));
                bokeh_acc += s_col * w;
                total_w += w;
            }
            base = bokeh_acc / total_w;
        }
    }

    vec3 color;
    if (u_aces_white_preserve == 1) {
        vec3 color_lin = srgb_to_linear_c(clamp(base, 0.0, 1.0));
        if (u_enable_bloom == 1) {
            vec3 bloom = texture(u_bloom_texture, v_uv).rgb;
            float b_lum = dot(bloom, vec3(0.2126, 0.7152, 0.0722));
            bloom = mix(vec3(b_lum), bloom, u_bloom_saturation);
            color_lin += bloom * u_bloom_intensity;
        }
        color_lin *= u_exposure;
        if (u_enable_aces == 1) {
            color_lin = aces_white_preserving(color_lin);
        }
        vec3 color_srgb = linear_to_srgb_c(color_lin);
        color_srgb = (color_srgb - 0.5) * u_contrast + 0.5;
        float lum = dot(color_srgb, vec3(0.2126, 0.7152, 0.0722));
        color = clamp(mix(vec3(lum), color_srgb, u_saturation), 0.0, 1.0);
    } else {
        vec3 color_raw = base;
        if (u_enable_bloom == 1) {
            vec3 bloom = linear_to_srgb_c(texture(u_bloom_texture, v_uv).rgb) * u_bloom_intensity;
            color_raw += bloom;
        }
        color_raw *= u_exposure;
        color_raw = (color_raw - 0.5) * u_contrast + 0.5;
        float lum = dot(color_raw, vec3(0.2126, 0.7152, 0.0722));
        color_raw = mix(vec3(lum), color_raw, u_saturation);
        if (u_enable_aces == 1) {
            color_raw = aces_film(color_raw);
        }
        color = clamp(color_raw, 0.0, 1.0);
    }

    if (u_enable_vignette == 1) {
        float vig = 1.0 - smoothstep(0.40, 0.90 * u_vignette_roundness, dist);
        color *= mix(1.0, vig, u_vignette_intensity);
    }

    if (u_film_grain > 0.0001) {
        vec2 p = v_uv * u_resolution;
        float t_step = floor(u_time * 24.0) / 24.0;
        const float phi1 = 0.7548776662466927;
        const float phi2 = 0.5698402909980532;
        vec2 seed1 = p * phi1 + vec2(t_step * 17.31, t_step * 31.73);
        vec2 seed2 = p * phi2 + vec2(t_step * 43.19, t_step * 11.27);
        float u1 = fract(sin(dot(seed1, vec2(12.9898, 78.233))) * 43758.5453);
        float u2 = fract(sin(dot(seed2, vec2(39.3461, 11.1357))) * 23421.6312);
        float tpdf_dither = (u1 + u2 - 1.0);
        float lum_g = dot(color, vec3(0.2126, 0.7152, 0.0722));
        float grain_weight = mix(0.40, 1.0, 4.0 * lum_g * (1.0 - lum_g));
        color += tpdf_dither * u_film_grain * grain_weight;
    }

    fragColor = format_output(color, base_alpha);
}
"""
