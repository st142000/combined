"""Solid and shadow-map GLSL 3.30 shader sources for the 3D pipeline."""

__all__ = [
    "_GL3D_SHADOW_FRAG_SRC",
    "_GL3D_SHADOW_VERT_SRC",
    "_GL3D_SOLID_FRAG_SRC",
    "_GL3D_SOLID_VERT_SRC",
]

_GL3D_SHADOW_VERT_SRC = """
#version 330 core
uniform mat4 u_model;
uniform mat4 u_light_vp;

in vec3 in_position;
in vec4 in_color;
out vec3 v_local_pos;
out float v_alpha;

void main() {
    v_local_pos = in_position;
    v_alpha = in_color.a;
    gl_Position = u_light_vp * u_model * vec4(in_position, 1.0);
}
"""

_GL3D_SHADOW_FRAG_SRC = """
#version 330 core
uniform float u_opacity;
uniform int u_clip_enabled;
uniform vec4 u_clip_plane;
in vec3 v_local_pos;
in float v_alpha;

void main() {
    if (v_alpha * u_opacity <= 0.004) {
        discard;
    }
    if (u_clip_enabled != 0 && dot(v_local_pos, u_clip_plane.xyz) > u_clip_plane.w) {
        discard;
    }
}
"""

_GL3D_SOLID_VERT_SRC = """
#version 330 core
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat3 u_normal_mat;
uniform float u_depth_bias;
uniform mat4 u_light_vp;

in vec3 in_position;
in vec3 in_normal;
in vec4 in_color;
in vec2 in_uv;

out vec3 v_world_pos;
out vec3 v_local_pos;
out vec3 v_normal;
out vec4 v_color;
out vec2 v_uv;
out vec4 v_shadow_coord;

void main() {
    vec4 world_p = u_model * vec4(in_position, 1.0);
    v_world_pos = world_p.xyz;
    v_local_pos = in_position;
    vec3 n_tr = u_normal_mat * in_normal;
    float n_tr_len = length(n_tr);
    v_normal = (n_tr_len > 1e-5) ? (n_tr / n_tr_len) : vec3(0.0, 0.0, 1.0);
    v_color = in_color;
    v_uv = in_uv;
    v_shadow_coord = u_light_vp * world_p;
    vec4 p = u_proj * u_view * world_p;
    p.z -= u_depth_bias * p.w;
    gl_Position = p;
}
"""

_GL3D_SOLID_FRAG_SRC = """
#version 330 core
uniform vec3 u_camera_pos;
uniform vec3 u_light_dir;        // Primary directional key light direction
uniform vec3 u_light_color;      // Primary directional key light color
uniform int u_light_count;       // 0/1 = default studio rig, 1..4 = explicit lights
uniform vec3 u_light_dirs[4];
uniform vec3 u_light_positions[4];
uniform vec3 u_light_colors[4];
uniform float u_light_intensities[4];
uniform float u_light_ranges[4];
uniform int u_light_types[4];    // 0 = directional, 1 = point

uniform float u_ambient;         // Ambient factor
uniform float u_specular_strength;
uniform float u_rim_strength;
uniform vec3 u_rim_color;
uniform float u_opacity;
uniform float u_base_opacity;
uniform float u_is_backface;

// Realistic PBR uniforms
uniform float u_roughness;             // Microfacet roughness [0.04 .. 1.0]
uniform float u_metallic;              // Metallic workflow [0.0 .. 1.0]
uniform float u_env_strength;          // Studio environment reflection intensity
uniform float u_wrap_diffuse;          // Diffuse wrap bleed (without color shift)
uniform float u_sss_strength;          // Opt-in biological subsurface red-scatter
uniform float u_clearcoat;             // Opt-in clearcoat weight [0.0 .. 1.0]
uniform float u_clearcoat_roughness;   // Clearcoat microfacet roughness [0.04 .. 1.0]
uniform vec3 u_emissive;               // Emissive linear/sRGB color
uniform float u_emissive_strength;     // Emissive HDR intensity

// Studio Cloth Lookdev (Phase 87 — Charlie micro-fiber sheen & procedural weave micro-normals)
uniform float u_sheen_strength;        // Charlie micro-fiber sheen weight [0.0 .. 1.0]
uniform float u_sheen_roughness;       // Charlie fiber lobe roughness [0.14 .. 1.0]
uniform vec3 u_sheen_tint;             // Micro-fiber sheen color tint (sRGB [0..1])
uniform float u_weave_scale;           // Procedural weave UV frequency
uniform float u_weave_strength;        // Procedural weave micro-normal amplitude [0.0 .. 0.35]
uniform int u_weave_type;              // 0 = cotton/plain, 1 = worsted twill, 2 = fleece/knit, 3 = legs+shoes hybrid

// PBR Texture maps
uniform int u_use_albedo_tex;
uniform sampler2D u_albedo_tex;
uniform int u_use_normal_tex;
uniform sampler2D u_normal_tex;
uniform float u_normal_scale;
uniform int u_use_roughness_tex;
uniform sampler2D u_roughness_tex;
uniform int u_use_metallic_tex;
uniform sampler2D u_metallic_tex;
uniform int u_use_mr_tex;              // Packed glTF MetallicRoughness (G=rough, B=metal)
uniform sampler2D u_mr_tex;

// Directional Shadow Map (PCF)
uniform int u_use_shadows;
uniform int u_receive_shadows;
uniform sampler2D u_shadow_tex;
uniform float u_shadow_bias;

uniform int u_target_bgra;             // Native Skia BGRA pixel layout match
uniform int u_is_wireframe;            // Unlit emissive CAD wireframe flag
uniform int u_shading_mode;            // 0 = ACES PBR, 1 = Exact 2.5D sRGB, 2 = Studio Skin PBR, 3 = Studio Anisotropic Hair, 4 = Studio Cloth PBR
uniform int u_tone_map;                // 1 = ACESFilm in-shader, 0 = defer full ACES to post-processor
uniform int u_fog_enabled;             // 1 = exponential atmospheric depth fog
uniform vec3 u_fog_color;              // Atmospheric fog color (sRGB [0..1])
uniform float u_fog_density;           // Exponential fog falloff density
uniform float u_fog_start;             // Camera distance before fog onset
uniform int u_alpha_pass;              // 0 = all, 1 = opaque only, 2 = translucent only
uniform int u_clip_enabled;
uniform vec4 u_clip_plane;             // visible when dot(v_local_pos, xyz) <= w
uniform float u_clip_rim_width;
uniform vec3 u_clip_rim_color;

in vec3 v_world_pos;
in vec3 v_local_pos;
in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;
in vec4 v_shadow_coord;

out vec4 fragColor;

// ── Physical Fresnel-Schlick ──
vec3 F_Schlick(vec3 F0, float cosTheta) {
    return F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// ── Trowbridge-Reitz GGX Normal Distribution ──
float D_GGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float NdotH2 = NdotH * NdotH;
    float denom = NdotH2 * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * denom * denom + 1e-5);
}

// ── Smith Geometry Masking / Shadowing ──
float G_SchlickGGX(float NdotV, float NdotL, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    float gv = NdotV / (NdotV * (1.0 - k) + k + 1e-5);
    float gl = NdotL / (NdotL * (1.0 - k) + k + 1e-5);
    return gv * gl;
}

// ── Phase 74b Mip-Collapse-Proof Albedo Sampling (Preserves Full Trilinear Mipmapping on Small Brows/Lashes!) ──
// Blocks ONLY catastrophic UV seam spikes (`> 0.24`, e.g. 0.5-1.0 wrap jumps) while preserving full hardware
// trilinear + anisotropic mipmapping for legitimate small-feature minification (e.g. 6px tall eyebrows: dFdy ~ 0.16)!
vec4 sampleAlbedoSafe(sampler2D tex, vec2 uv) {
    vec2 dx = dFdx(uv);
    vec2 dy = dFdy(uv);
    float max_g = 0.11;
    float lx = length(dx);
    float ly = length(dy);
    if (lx > max_g) {
        dx *= (max_g / lx);
    }
    if (ly > max_g) {
        dy *= (max_g / ly);
    }
    return textureGrad(tex, uv, dx, dy);
}

// ── Tangent-Free Screen-Space Normal Perturbation ──
vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv, vec3 mapN, float scale) {
    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float uvEnergy = dot(duv1, duv1) + dot(duv2, duv2);
    if (uvEnergy < 1e-10) {
        return N;
    }
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-10);
    // Phase 65 UV-compression damping: prevents stretched/compressed joint triangles from destabilizing TBN
    float uv_grad_p = length(duv1) + length(duv2);
    float uv_damp = 1.0 - smoothstep(0.06, 0.22, uv_grad_p);
    vec3 tangentN = mapN * 2.0 - 1.0;
    tangentN.xy *= scale * uv_damp;
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    return normalize(TBN * tangentN);
}

// ── Estevez & Kulla (Sony Pictures Imageworks / OpenPBR) Charlie Micro-Fiber Sheen ──
float D_Charlie(float rough, float NoH) {
    float r = clamp(rough, 0.14, 1.0);
    float invR = 1.0 / r;
    float cos2h = NoH * NoH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * 3.14159265);
}

float V_Neubelt(float NoV, float NoL) {
    return clamp(1.0 / (4.0 * (NoL + NoV - NoL * NoV) + 1e-4), 0.0, 2.5);
}

// ── Phase 87 Anti-Aliased Procedural Fabric Weave Micro-Normal & Valley AO ──
// Evaluates screen-space TBN warp/weft/twill/fleece relief with automatic Nyquist mip-fading
// (`fwidth(uv * scale)`) so fabric looks tactile up close with ZERO moire at full-body distance.
vec4 evalClothWeaveNormal(vec3 N, vec3 worldPos, vec2 uv, float scale, float strength, int wType) {
    if (strength <= 0.001 || scale <= 1.0) {
        return vec4(N, 1.0);
    }
    vec2 suv = uv * scale;
    vec2 dx_s = dFdx(suv);
    vec2 dy_s = dFdy(suv);
    float freq = max(length(dx_s), length(dy_s));
    float nyq = 1.0 - smoothstep(0.18, 0.48, freq);
    if (nyq <= 0.005) {
        return vec4(N, 1.0);
    }

    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float uvEnergy = dot(duv1, duv1) + dot(duv2, duv2);
    if (uvEnergy < 1e-10) {
        return vec4(N, 1.0);
    }
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-10);
    float uv_damp = 1.0 - smoothstep(0.06, 0.22, length(duv1) + length(duv2));

    float pu = suv.x * 6.2831853;
    float pv = suv.y * 6.2831853;
    vec2 g_xy = vec2(0.0);
    float valley = 1.0;

    if (wType == 1) {
        // Worsted 45-deg diagonal suit twill + subtle cross-yarn beat
        float diag = (pu + pv) * 0.85;
        float c_tw = cos(diag);
        float s_tw = sin(diag);
        float c_cr = cos((pu - pv) * 0.42);
        g_xy = vec2(c_tw * 0.78 + c_cr * 0.22, c_tw * 0.78 - c_cr * 0.22);
        valley = 1.0 - 0.042 * (0.5 - 0.5 * s_tw) * nyq;
    } else if (wType == 2) {
        // Brushed hoodie fleece / vertical rib knit
        float wale = cos(pu * 0.72);
        float nap = cos(pv * 1.15 + sin(pu * 0.36) * 1.4);
        g_xy = vec2(wale * 0.85, nap * 0.45);
        valley = 1.0 - 0.055 * (0.5 - 0.5 * sin(pu * 0.72)) * nyq;
    } else {
        // Combed cotton plain / jersey interlock weave
        float su = sin(pu);
        float cu = cos(pu);
        float sv = sin(pv);
        float cv = cos(pv);
        g_xy = vec2(cu * sv * 0.65 + cu * 0.25, su * cv * 0.65 + cv * 0.25);
        valley = 1.0 - 0.036 * (0.5 - 0.5 * su * sv) * nyq;
    }

    float eff_s = strength * nyq * uv_damp;
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    vec3 N_out = normalize(TBN * normalize(vec3(g_xy * eff_s, 1.0)));
    return vec4(N_out, valley);
}

// ── Phase 87 3-Panel Studio Cyclorama Diffuse IBL ──
vec3 studioDiffuseIBL(vec3 N) {
    float up = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float key_side = clamp(dot(N, normalize(vec3(0.42, 0.62, 0.66))) * 0.5 + 0.5, 0.0, 1.0);
    float fill_side = clamp(dot(N, normalize(vec3(-0.68, 0.24, 0.69))) * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky_box = vec3(0.96, 0.94, 0.92) * (0.48 * up + 0.32 * key_side);
    vec3 cool_fill = vec3(0.84, 0.90, 1.00) * (0.28 * fill_side);
    vec3 floor_bnc = vec3(0.76, 0.74, 0.72) * (0.18 * (1.0 - up));
    return sky_box + cool_fill + floor_bnc;
}

// ── Analytical Studio HDRI Environment Reflection ──
vec3 studioEnv(vec3 r, float rough) {
    vec3 sb1_dir = normalize(vec3(0.5, 0.8, -0.6));
    float sb1 = pow(max(dot(r, sb1_dir), 0.0), mix(36.0, 2.5, rough));

    vec3 sb2_dir = normalize(vec3(-0.6, 0.5, -0.7));
    float sb2 = pow(max(dot(r, sb2_dir), 0.0), mix(24.0, 2.0, rough));

    vec3 sb3_dir = normalize(vec3(0.0, 0.2, -0.95));
    float sb3 = pow(max(dot(r, sb3_dir), 0.0), mix(28.0, 1.8, rough));

    vec3 sb4_dir = normalize(vec3(0.2, 0.7, 0.7));
    float sb4 = pow(max(dot(r, sb4_dir), 0.0), mix(45.0, 3.5, rough));

    float horiz = clamp(r.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyAmb = mix(vec3(0.08, 0.10, 0.14), vec3(0.20, 0.24, 0.32), pow(horiz, 1.2));

    return skyAmb + vec3(2.6, 2.4, 2.0) * sb1 * 2.4
                  + vec3(1.4, 1.8, 2.4) * sb2 * 1.8
                  + vec3(1.8, 1.8, 2.0) * sb3 * 1.6
                  + vec3(2.0, 2.0, 2.2) * sb4 * 1.3;
}

// ── ACES Filmic Tone Mapping ──
vec3 ACESFilm(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// ── Phase 87 16-Tap Rotated Vogel Disk PCF Soft Directional Shadows ──
float sampleShadowFactor(vec3 N, vec3 L) {
    if (u_use_shadows == 0 || u_receive_shadows == 0) {
        return 1.0;
    }
    vec3 projCoords = v_shadow_coord.xyz / max(v_shadow_coord.w, 1e-5);
    vec3 uvz = projCoords * 0.5 + 0.5;
    if (uvz.z > 1.0 || uvz.x < 0.0 || uvz.x > 1.0 || uvz.y < 0.0 || uvz.y > 1.0) {
        return 1.0;
    }
    float ndl = max(dot(N, L), 0.0);
    float bias = max(u_shadow_bias * (1.0 - ndl), u_shadow_bias * 0.38);
    vec2 texelSize = 1.0 / vec2(textureSize(u_shadow_tex, 0));
    float penumbra = 2.15;
    // Jimenez interleaved gradient noise per-pixel rotation (zero banding, silky soft studio shadows!)
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float rot = ign * 6.2831853;
    float shadow = 0.0;
    for (int k = 0; k < 16; ++k) {
        float r_v = sqrt((float(k) + 0.5) / 16.0);
        float th_v = float(k) * 2.39996323 + rot;
        vec2 off_v = vec2(cos(th_v), sin(th_v)) * (r_v * penumbra) * texelSize;
        float pcfDepth = texture(u_shadow_tex, uvz.xy + off_v).r;
        shadow += ((uvz.z - bias) > pcfDepth) ? 1.0 : 0.0;
    }
    return 1.0 - (shadow / 16.0) * 0.86;
}

void evalLight(
    vec3 L, vec3 lightRad, vec3 N, vec3 V, float NdotV,
    vec3 diffColor, vec3 F0, float rough, float metal, float wrap,
    float spec_str, float cc_weight, float cc_rough,
    inout vec3 diffuseAcc, inout vec3 specAcc, inout vec3 ccAcc
) {
    vec3 H = normalize(L + V);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float wrapDiff = max((dot(N, L) + wrap) / (1.0 + wrap), 0.0);
    diffuseAcc += diffColor * wrapDiff * lightRad;

    vec3 F = F_Schlick(F0, VdotH);
    float D = D_GGX(NdotH, rough);
    float G = G_SchlickGGX(NdotV, NdotL, rough);
    specAcc += (D * G * F) / (4.0 * NdotV * NdotL + 1e-4) * lightRad * NdotL * spec_str;

    if (cc_weight > 0.001) {
        float Dc = D_GGX(NdotH, cc_rough);
        float Gc = G_SchlickGGX(NdotV, NdotL, cc_rough);
        vec3 Fc = F_Schlick(vec3(0.04), VdotH);
        ccAcc += (Dc * Gc * Fc) / (4.0 * NdotV * NdotL + 1e-4) * lightRad * NdotL * cc_weight;
    }
}

void main() {
    float clip_dist = 1e6;
    if (u_clip_enabled != 0) {
        clip_dist = u_clip_plane.w - dot(v_local_pos, u_clip_plane.xyz);
        if (clip_dist < 0.0) {
            discard;
        }
    }

    if (u_is_wireframe != 0) {
        float alpha = clamp(v_color.a * u_opacity, 0.0, 1.0);
        vec3 col = clamp(v_color.rgb, 0.0, 1.0);
        if (u_target_bgra != 0) {
            fragColor = vec4(col.b, col.g, col.r, alpha);
        } else {
            fragColor = vec4(col, alpha);
        }
        return;
    }

    if (u_shading_mode == 1) {
        if (u_opacity * v_color.a <= 0.004) {
            discard;
        }
        vec4 albedoSample = (u_use_albedo_tex != 0) ? sampleAlbedoSafe(u_albedo_tex, v_uv) : vec4(1.0);
        vec3 baseSrgb = clamp(v_color.rgb * albedoSample.rgb, 0.0, 1.0);
        float alpha = clamp(u_opacity * v_color.a * albedoSample.a, 0.0, 1.0);
        if (u_alpha_pass == 1 && alpha < 0.98) {
            discard;
        }
        if (u_alpha_pass == 2 && (alpha >= 0.98 || alpha <= 0.004)) {
            discard;
        }
        if (u_alpha_pass == 0 && alpha <= 0.004) {
            discard;
        }
        float n_len_2d = length(v_normal);
        vec3 N_raw = (n_len_2d > 1e-4) ? (v_normal / n_len_2d) : vec3(0.0, 0.0, 1.0);
        vec3 v_vec_2d = u_camera_pos - v_world_pos;
        float v_len_2d = length(v_vec_2d);
        vec3 V_2d = (v_len_2d > 1e-5) ? (v_vec_2d / v_len_2d) : vec3(0.0, 0.0, 1.0);
        float raw_ndv = dot(N_raw, V_2d);
        vec3 N_2d = (raw_ndv < 0.0) ? -N_raw : N_raw;
        vec3 L_k = normalize((u_light_count >= 1) ? u_light_dirs[0] : u_light_dir);
        vec3 L_fill = normalize((u_light_count >= 2) ? u_light_dirs[1] : vec3(-0.45, -0.35, 0.84));
        float front_f = clamp(abs(raw_ndv), 0.0, 1.0);
        float dir_lit = clamp(dot(N_2d, L_k) * 0.5 + 0.5, 0.0, 1.0);
        // Sculpted lineless 3D form contrast: crisp key-side volume + clean edge roll-off (no ink outline needed!)
        float key_sheen = smoothstep(0.66, 0.96, dir_lit) * 0.032 * smoothstep(0.18, 0.55, front_f);
        float form_f = mix(0.77, 1.05, pow(dir_lit, 0.92)) * mix(0.84, 1.00, pow(front_f, 0.44)) + key_sheen;
        // Only rim-light true front-facing, key-lit outer silhouettes (never folded backfaces or bent inner creases)
        float front_vis = smoothstep(0.03, 0.26, raw_ndv) * smoothstep(0.18, 0.65, dir_lit);
        float rim_25d = pow(1.0 - front_f, 2.6) * (u_rim_strength * 1.18) * front_vis;

        // High-budget studio feature-film skin & cornea look-dev:
        //   - Soft beauty-dish wrap key + gentle fill + warm lower reflector bounce (ZERO muddy shadows under nose/lip/chin!)
        //   - Warm rosy-peach subsurface scatter across shadow terminator
        //   - Velvety satin skin sheen on forehead, cheekbones, nose & lips + crisp wet corneal clearcoat on eyeballs!
        float skin_sss = clamp((u_sss_strength - 0.14) / 0.12, 0.0, 1.0);
        vec3 lit_rgb = baseSrgb * form_f;
        vec3 sss_25d = vec3(0.0);
        vec3 spec_25d = vec3(0.0);
        if (skin_sss > 0.001) {
            float k_wrap = clamp((dot(N_2d, L_k) + 0.72) / 1.72, 0.0, 1.0);
            float f_wrap = clamp((dot(N_2d, L_fill) + 0.72) / 1.72, 0.0, 1.0);
            // Soft studio lower-front bounce reflector card lifts downward planes (under nose/lip/chin) cleanly!
            vec3 L_bounce = normalize(vec3(0.0, -0.40, 0.92));
            float b_wrap = clamp((dot(N_2d, L_bounce) + 0.65) / 1.65, 0.0, 1.0);
            float lit_key = clamp(0.58 * k_wrap + 0.27 * f_wrap + 0.15 * b_wrap, 0.0, 1.0);
            float lit_s = clamp(0.76 * lit_key + 0.24 * pow(front_f, 0.42), 0.0, 1.0);
            // Luminous warm-peach studio shadow floor (never dirty grey-brown!) -> porcelain-clean studio highlights
            vec3 sh_col = vec3(0.878, 0.812, 0.778);
            vec3 hi_col = vec3(1.005, 0.996, 0.988);
            vec3 skin_form = mix(sh_col, hi_col, smoothstep(0.0, 1.0, lit_s));
            lit_rgb = baseSrgb * mix(vec3(form_f), skin_form, skin_sss);
            // Warm hemoglobin subsurface glow right along the gentle shadow terminator
            float term_w = pow(clamp(1.0 - abs(dot(N_2d, L_k) + 0.08), 0.0, 1.0), 1.6);
            sss_25d = baseSrgb * vec3(1.08, 0.56, 0.42) * term_w * (0.042 * skin_sss);
            // Velvety satin studio skin sheen (broad soft micro-pore specular on forehead, nose bridge, cheeks & lips!)
            if (u_specular_strength > 0.05) {
                vec3 H_sk = normalize(L_k + V_2d);
                float ndh_sk = max(dot(N_2d, H_sk), 0.0);
                float sk_exp = mix(10.0, 38.0, clamp(1.0 - u_roughness, 0.0, 1.0));
                float sk_spec = pow(ndh_sk, sk_exp) * (u_specular_strength * 0.24) * smoothstep(0.15, 0.65, front_f);
                spec_25d += vec3(1.0, 0.975, 0.95) * sk_spec * skin_sss;
            }
            // Gentle symmetric Fresnel studio rim separation so shadow-side cheek & jaw stay luminous and crisp!
            float fill_rim = pow(1.0 - front_f, 3.0) * (u_rim_strength * 0.55) * smoothstep(0.04, 0.28, raw_ndv);
            rim_25d = max(rim_25d, fill_rim);
        } else if (u_sss_strength > 0.001) {
            float sss_wrap = pow(clamp(1.0 - abs(dot(N_2d, L_k)), 0.0, 1.0), 1.5) * clamp(dot(-V_2d, L_k) * 0.5 + 0.5, 0.0, 1.0);
            sss_25d = baseSrgb * vec3(1.12, 0.48, 0.28) * sss_wrap * u_sss_strength * 0.42;
        }
        // Wet corneal clearcoat highlight for glossy 3D eyeballs (activated only when u_clearcoat > 0.05!)
        if (u_clearcoat > 0.05) {
            vec3 H_cc = normalize(L_k + V_2d);
            float ndh_cc = max(dot(N_2d, H_cc), 0.0);
            float cc_exp = mix(32.0, 180.0, clamp(1.0 - u_clearcoat_roughness, 0.0, 1.0));
            float cc_spec = pow(ndh_cc, cc_exp) * (u_clearcoat * 0.34);
            spec_25d += vec3(1.0, 0.995, 0.99) * cc_spec;
        }
        vec3 outSrgb = clamp(lit_rgb + sss_25d + spec_25d + u_rim_color * rim_25d, 0.0, 1.0);
        if (u_target_bgra != 0) {
            fragColor = vec4(outSrgb.b, outSrgb.g, outSrgb.r, alpha);
        } else {
            fragColor = vec4(outSrgb, alpha);
        }
        return;
    }

    if (u_shading_mode == 2) {
        // ── High-Budget Studio Skin & Cornea PBR (`shading_mode="studio_skin"`) ──
        // Combines exact brand sRGB skin fidelity with tangent-space normal maps, glTF-standard roughness
        // maps, RGB channel-shifted subsurface scattering, dual-lobe GGX satin skin sheen, wet corneal
        // clearcoat, and soft studio 3-point + bounce contrast (~74-84 luminance span matching studio references).
        if (u_opacity * v_color.a <= 0.004) {
            discard;
        }
        vec4 albedoSample = (u_use_albedo_tex != 0) ? sampleAlbedoSafe(u_albedo_tex, v_uv) : vec4(1.0);
        vec3 baseSrgb = clamp(v_color.rgb * albedoSample.rgb, 0.0, 1.0);
        float alpha = clamp(u_opacity * v_color.a * albedoSample.a, 0.0, 1.0);
        if (u_alpha_pass == 1 && alpha < 0.98) {
            discard;
        }
        if (u_alpha_pass == 2 && (alpha >= 0.98 || alpha <= 0.004)) {
            discard;
        }
        if (u_alpha_pass == 0 && alpha <= 0.004) {
            discard;
        }

        float n_len_st = length(v_normal);
        vec3 N_raw = (n_len_st > 1e-4) ? (v_normal / n_len_st) : vec3(0.0, 0.0, 1.0);
        vec3 v_vec_st = u_camera_pos - v_world_pos;
        float v_len_st = length(v_vec_st);
        vec3 V_st = (v_len_st > 1e-5) ? (v_vec_st / v_len_st) : vec3(0.0, 0.0, 1.0);
        float raw_ndv = dot(N_raw, V_st);
        // Phase 65 Fold-Safe Watertight Skin Normal:
        // Never invert `-N_raw` on closed skin manifolds (`u_sss_strength > 0.12`) so compressed joint/facial
        // folds darken organically instead of flipping toward the camera and flashing bright!
        vec3 N_st = (u_sss_strength > 0.12) ? N_raw : ((raw_ndv < 0.0) ? -N_raw : N_raw);
        if (u_use_normal_tex != 0) {
            N_st = perturbNormal(N_st, v_world_pos, v_uv, texture(u_normal_tex, v_uv).rgb, u_normal_scale);
        }
        float NdotV_st = max(dot(N_st, V_st), 1e-4);
        float n_var_st = length(fwidth(N_raw));

        float rough_st = clamp(u_roughness, 0.05, 0.95);
        if (u_use_roughness_tex != 0) {
            rough_st = clamp(rough_st * texture(u_roughness_tex, v_uv).r, 0.08, 0.95);
        }

        vec3 L_key = normalize((u_light_count >= 1) ? u_light_dirs[0] : u_light_dir);
        vec3 L_fill = normalize((u_light_count >= 2) ? u_light_dirs[1] : vec3(-0.48, -0.22, 0.85));
        vec3 L_bnc = normalize(vec3(0.0, -0.42, 0.91));
        vec3 L_rim = normalize(vec3(-0.55, 0.55, -0.62));

        float shadowVis_st = sampleShadowFactor(N_st, L_key);
        float sss_vis = mix(0.54, 1.0, shadowVis_st);

        vec3 outSrgb;
        if (u_sss_strength > 0.12) {
            // Pre-integrated RGB channel-shifted subsurface wrap (tighter wrap restores 3D cheek/temple/jaw turn)
            float ndl_k = dot(N_st, L_key);
            float ndl_f = dot(N_st, L_fill);
            float ndl_b = dot(N_st, L_bnc);
            vec3 k_wrap = vec3(
                clamp((ndl_k + 0.48) / 1.48, 0.0, 1.0),
                clamp((ndl_k + 0.32) / 1.32, 0.0, 1.0),
                clamp((ndl_k + 0.22) / 1.22, 0.0, 1.0)
            ) * sss_vis;
            vec3 f_wrap = vec3(
                clamp((ndl_f + 0.52) / 1.52, 0.0, 1.0),
                clamp((ndl_f + 0.42) / 1.42, 0.0, 1.0),
                clamp((ndl_f + 0.36) / 1.36, 0.0, 1.0)
            );
            float b_wrap = clamp((ndl_b + 0.48) / 1.48, 0.0, 1.0);

            // Balanced overhead studio beauty-dish key + opposing eye-level reflector fill + soft chin bounce
            vec3 irr = 0.66 * k_wrap + 0.26 * f_wrap + 0.08 * vec3(b_wrap);
            vec3 lit_s = clamp(0.92 * irr + 0.08 * vec3(pow(NdotV_st, 0.65)), 0.0, 1.0);

            // Luminance-adaptive warm shadow floor & highlight ceiling (prevents R=255 blowout on light skin
            // while preserving rich warm melanin contrast on medium & dark complexions)
            float skin_luma = dot(baseSrgb, vec3(0.299, 0.587, 0.114));
            float dark_t = clamp((0.76 - skin_luma) / 0.38, 0.0, 1.0);
            float fair_t = clamp((skin_luma - 0.78) / 0.14, 0.0, 1.0);
            vec3 sh_col = mix(vec3(0.540, 0.402, 0.352), vec3(0.425, 0.285, 0.238), dark_t);
            vec3 hi_col = mix(vec3(1.012, 1.004, 0.996), vec3(0.962, 0.948, 0.936), fair_t);
            vec3 skin_form = mix(sh_col, hi_col, smoothstep(vec3(0.02), vec3(0.96), lit_s));
            vec3 lit_rgb = baseSrgb * skin_form;

            // Hemoglobin subsurface glow peaking smoothly across the shadow terminator
            float term_w = pow(clamp(1.0 - abs(ndl_k + 0.06), 0.0, 1.0), 1.85);
            vec3 sss_glow = baseSrgb * vec3(1.16, 0.44, 0.28) * term_w * (0.105 * clamp(u_sss_strength * 3.0, 0.0, 1.0));

            // Physical thin-cartilage ear Thickness SSS transmission (GDC Barre-Brisebois / MetaHuman approximation):
            // Activates smoothly ONLY inside the two dedicated ear UV islands (`v_uv.y > 0.875`, left/right margins),
            // transmitting warm crimson-amber backlit & rim-lit light through the thin outer helix rim, scapha & earlobe
            // while remaining 0.0 on the thick anterior cheek border, deep concha core & solid cranium!
            if (v_uv.y > 0.875 && (v_uv.x < 0.22 || v_uv.x > 0.78)) {
                float uc_e = (v_uv.x > 0.5) ? 0.890 : 0.110;
                float dv_e = (v_uv.x - uc_e) / 0.092;
                float du_e = (0.935 - v_uv.y) / 0.048;
                float r_e = length(vec2(du_e, dv_e));
                float thin_rim = smoothstep(0.46, 0.82, r_e) * (1.0 - smoothstep(0.96, 1.12, r_e));
                float thin_lobe = (1.0 - smoothstep(-0.78, -0.34, dv_e)) * (1.0 - smoothstep(0.55, 1.05, r_e));
                float thick_ant_mask = 1.0 - smoothstep(0.32, 0.64, du_e);
                float ear_thin = clamp((thin_rim * 0.90 + thin_lobe * 0.85) * thick_ant_mask, 0.0, 1.0);
                // Strictly backlit-gated cartilage transmission (zero orange-red discoloration under front studio key!)
                vec3 H_tr_k = normalize(L_key + N_st * 0.36);
                float tr_k = pow(clamp(dot(V_st, -H_tr_k), 0.0, 1.0), 2.8);
                vec3 H_tr_r = normalize(L_rim + N_st * 0.34);
                float tr_r = pow(clamp(dot(V_st, -H_tr_r), 0.0, 1.0), 3.2) * (1.0 - max(ndl_k, 0.0) * 0.78);
                float ear_trans = ear_thin * (0.35 * tr_k + 0.22 * tr_r);
                sss_glow += baseSrgb * vec3(1.10, 0.52, 0.36) * ear_trans * (0.045 * clamp(u_sss_strength * 3.0, 0.0, 1.0));
            }

            // Phase 65 Global Stress-Proof Skin Specular + Toksvig Curvature Anti-Aliasing:
            //   - Automatically widens effective roughness wherever `fwidth(N_raw)` spikes (compressed creases/ridges)
            //   - Tints specular subtly with warm skin chroma so highlights never desaturate into white lines!
            float crease_var = smoothstep(0.08, 0.42, n_var_st);
            float rough_eff = clamp(rough_st + crease_var * 0.24, 0.08, 0.96);
            vec3 H_k = normalize(L_key + V_st);
            float ndh_k = max(dot(N_st, H_k), 0.0);
            float vdh_k = max(dot(V_st, H_k), 0.0);
            float ndl_pos = max(ndl_k, 0.0);
            float F_sk = 0.026 + 0.974 * pow(1.0 - vdh_k, 5.0);
            float D_lobe1 = D_GGX(ndh_k, max(0.44, rough_eff * 1.04));
            float D_lobe2 = D_GGX(ndh_k, min(0.96, rough_eff + 0.30));
            float spec_val = (0.45 * D_lobe1 + 0.55 * D_lobe2) * F_sk * ndl_pos * sss_vis * (u_specular_strength * 0.30) * (1.0 - 0.45 * crease_var);
            vec3 spec_tint = mix(vec3(1.0, 0.984, 0.968), clamp(baseSrgb * 1.16, 0.0, 1.0), 0.40);
            vec3 spec_st = spec_tint * clamp(spec_val, 0.0, 0.075);

            // Crease-suppressed warm subsurface rim separation (ZERO white lines inside stressed/compressed folds!)
            float crease_damp = 1.0 - smoothstep(0.08, 0.36, n_var_st);
            float rim_vis = smoothstep(0.05, 0.32, raw_ndv) * (0.45 + 0.55 * clamp(dot(N_st, L_rim) * 0.5 + 0.5, 0.0, 1.0)) * mix(0.35, 1.0, sss_vis) * crease_damp;
            float rim_f = pow(1.0 - NdotV_st, 3.0) * (u_rim_strength * 0.85) * rim_vis;
            vec3 rim_tint = mix(clamp(baseSrgb * 1.18, 0.0, 1.0), u_rim_color, 0.25);
            vec3 skin_ibl = baseSrgb * studioDiffuseIBL(N_st) * (0.045 * clamp(u_env_strength * 4.0, 0.0, 1.0)) * (1.0 - 0.55 * lit_s);
            outSrgb = clamp(lit_rgb + skin_ibl + sss_glow + spec_st + rim_tint * rim_f, 0.0, 1.0);
        } else if (u_sss_strength > 0.03) {
            // Phase 52 Wet Dental Enamel & Oral Mucosa PBR (`mat_mouth`: `sss_strength ~ 0.08`):
            //   - Warm dentin subsurface wrap (red wraps wider than blue -> natural ivory shadow, ZERO cool grey!)
            //   - Hydrated saliva enamel sheen (`u_clearcoat`) gated by surface luminance so matte dark throat stays dry
            //   - Zero cool-blue corneal sky-dome reflection glaze & zero artificial white rim inside the mouth!
            float ndl_k = dot(N_st, L_key);
            float ndl_f = dot(N_st, L_fill);
            float ndl_b = dot(N_st, L_bnc);
            vec3 k_en = vec3(
                clamp((ndl_k + 0.56) / 1.56, 0.0, 1.0),
                clamp((ndl_k + 0.44) / 1.44, 0.0, 1.0),
                clamp((ndl_k + 0.34) / 1.34, 0.0, 1.0)
            ) * sss_vis;
            vec3 f_en = vec3(
                clamp((ndl_f + 0.58) / 1.58, 0.0, 1.0),
                clamp((ndl_f + 0.48) / 1.48, 0.0, 1.0),
                clamp((ndl_f + 0.40) / 1.40, 0.0, 1.0)
            );
            float b_en = clamp((ndl_b + 0.52) / 1.52, 0.0, 1.0);
            vec3 irr_en = 0.64 * k_en + 0.28 * f_en + 0.08 * vec3(b_en);
            vec3 sh_en = vec3(0.62, 0.52, 0.46);
            vec3 hi_en = vec3(1.04, 1.02, 0.99);
            vec3 lit_rgb = baseSrgb * mix(sh_en, hi_en, smoothstep(vec3(0.02), vec3(0.95), irr_en));

            // Soft hydrated wet-enamel specular (modulated by base luminance so deep dark throat stays matte!)
            vec3 spec_en = vec3(0.0);
            float enamel_luma = dot(baseSrgb, vec3(0.299, 0.587, 0.114));
            float wet_mask = smoothstep(0.14, 0.52, enamel_luma);
            if (u_clearcoat > 0.05 && wet_mask > 0.001) {
                float r_en = clamp(u_clearcoat_roughness, 0.08, 0.35);
                vec3 H_ek = normalize(L_key + V_st);
                float ndh_ek = max(dot(N_st, H_ek), 0.0);
                float D_ek = D_GGX(ndh_ek, r_en);
                float F_ek = 0.04 + 0.96 * pow(1.0 - max(dot(V_st, H_ek), 0.0), 5.0);
                float sp_k = D_ek * F_ek * max(ndl_k, 0.0) * (u_clearcoat * 0.32) * wet_mask;
                vec3 H_ef = normalize(L_fill + V_st);
                float D_ef = D_GGX(max(dot(N_st, H_ef), 0.0), min(0.45, r_en * 1.45));
                float sp_f = D_ef * 0.035 * max(ndl_f, 0.0) * (u_clearcoat * 0.14) * wet_mask;
                spec_en = vec3(1.0, 0.992, 0.978) * clamp(sp_k + sp_f, 0.0, 0.34);
            }
            outSrgb = clamp(lit_rgb + spec_en, 0.0, 1.0);
        } else if (u_use_albedo_tex != 0 && u_clearcoat > 0.50) {
            // Phase 58 Physical Snell's-Law Corneal Refraction + Recessed Concave Iris Dish + Crisp World-Locked Catchlights:
            //   - Refracts view ray through aqueous humor (`eta = 1/1.336 = 0.7485`) into the recessed iris plane!
            //   - Dual-normal lighting: concave iris dish receives natural opposite-key refractive caustic depth,
            //     while outer curved wet corneal glass catches sharp, world-locked studio softbox reflections!
            vec2 d_uv_e = v_uv - vec2(0.5);
            float r_uv_e = length(d_uv_e);
            float r_lim_uv = 0.156;
            float iris_m = 1.0 - smoothstep(r_lim_uv * 0.84, r_lim_uv * 1.02, r_uv_e);
            float r_norm_i = clamp(r_uv_e / r_lim_uv, 0.0, 1.0);
            float h_dome = iris_m * (1.0 - r_norm_i * r_norm_i);

            vec3 dp1_e = dFdx(v_world_pos);
            vec3 dp2_e = dFdy(v_world_pos);
            vec2 duv1_e = dFdx(v_uv);
            vec2 duv2_e = dFdy(v_uv);
            float uvE_e = dot(duv1_e, duv1_e) + dot(duv2_e, duv2_e);
            vec2 uv_sample = v_uv;
            vec3 N_iris_dish = N_st;
            if (uvE_e > 1e-10 && iris_m > 0.002) {
                vec3 T_e = cross(dp2_e, N_st) * duv1_e.x + cross(N_st, dp1_e) * duv2_e.x;
                vec3 B_e = cross(dp2_e, N_st) * duv1_e.y + cross(N_st, dp1_e) * duv2_e.y;
                float tlen_e = length(T_e);
                float blen_e = length(B_e);
                if (tlen_e > 1e-6 && blen_e > 1e-6) {
                    T_e /= tlen_e;
                    B_e /= blen_e;
                    vec3 R_in = refract(-V_st, N_st, 0.7485);
                    float refr_denom = max(0.35, -dot(R_in, N_st));
                    vec2 duv_refr = vec2(dot(R_in, T_e), dot(R_in, B_e)) * (h_dome * 0.030 / refr_denom);
                    uv_sample = clamp(v_uv + duv_refr, vec2(0.01), vec2(0.99));
                    vec2 rad_uv_dir = d_uv_e / max(1e-4, r_uv_e);
                    N_iris_dish = normalize(N_st - (T_e * rad_uv_dir.x + B_e * rad_uv_dir.y) * (0.42 * r_norm_i * iris_m));
                }
            }
            vec3 eyeBase = clamp(v_color.rgb * texture(u_albedo_tex, uv_sample).rgb, 0.0, 1.0);

            float ndl_k = dot(N_st, L_key);
            float ndl_f = dot(N_st, L_fill);
            float k_sc = clamp((ndl_k + 0.52) / 1.52, 0.0, 1.0) * sss_vis;
            float f_sc = clamp((ndl_f + 0.55) / 1.55, 0.0, 1.0);
            float lum_sc = mix(0.68, 1.05, clamp(0.70 * k_sc + 0.30 * f_sc, 0.0, 1.0));

            float ndl_ir = dot(N_iris_dish, L_key);
            float caustic_ir = pow(clamp((ndl_ir + 0.25) / 1.25, 0.0, 1.0), 1.8) * smoothstep(0.32, 0.78, r_norm_i) * (1.0 - smoothstep(0.84, 1.0, r_norm_i));
            float lum_ir = mix(0.74, 1.06, clamp(0.65 * clamp((ndl_ir + 0.40) / 1.40, 0.0, 1.0) + 0.35 * f_sc, 0.0, 1.0));
            vec3 lit_rgb = eyeBase * mix(lum_sc, lum_ir, iris_m) + eyeBase * vec3(0.38, 0.28, 0.18) * (caustic_ir * iris_m * 0.42);

            // Smooth anti-aliased studio softbox & canopy reflections (zero blocky/pixelated white specks!)
            float r_cc = clamp(max(u_clearcoat_roughness, 0.052), 0.052, 0.22);
            vec3 H_cc = normalize(L_key + V_st);
            float ndh_cc = max(dot(N_st, H_cc), 0.0);
            float D_cc = D_GGX(ndh_cc, r_cc);
            float F_cc = 0.030 + 0.970 * pow(1.0 - max(dot(V_st, H_cc), 0.0), 5.0);
            float cc_key = D_cc * F_cc * max(ndl_k, 0.0) * (u_clearcoat * 0.16);

            vec3 H_cf = normalize(L_fill + V_st);
            float ndh_cf = max(dot(N_st, H_cf), 0.0);
            float D_cf = D_GGX(ndh_cf, max(0.065, r_cc * 1.35));
            float cc_fill = D_cf * 0.026 * max(ndl_f, 0.0) * (u_clearcoat * 0.12);

            // Phase 67 Classic Studio 10:30 Off-Axis Catchlight + 4:30 Subtle Counter-Bounce
            // (keeps top-center 12:00 iris cohesive so the pupil reads centered & locked on the camera!)
            vec3 R_ref = reflect(-V_st, N_st);
            float win_ref = smoothstep(0.942, 0.990, dot(R_ref, normalize(vec3(-0.46, 0.36, 0.81)))) * (0.44 + 0.50 * iris_m);
            float win_fill = smoothstep(0.955, 0.993, dot(R_ref, normalize(vec3(0.44, -0.14, 0.89)))) * 0.22;
            float canopy_ref = smoothstep(0.42, 0.94, R_ref.y) * smoothstep(0.15, 0.78, R_ref.z) * (0.10 + 0.14 * iris_m);
            float fres_env = pow(1.0 - NdotV_st, 4.0) * (0.05 + 0.08 * iris_m) * smoothstep(0.05, 0.65, R_ref.y);

            vec3 spec_eye = vec3(1.0, 0.996, 0.992) * clamp(cc_key + win_ref * 0.52, 0.0, 0.78)
                          + vec3(0.96, 0.98, 1.0) * clamp(cc_fill + win_fill * 0.30, 0.0, 0.32)
                          + vec3(0.90, 0.94, 0.98) * (canopy_ref + fres_env);
            outSrgb = clamp(lit_rgb + spec_eye, 0.0, 1.0);
        } else {
            // Non-skin studio head parts (wet tear meniscus clearcoat + alpha-feathered eyelashes & brows)
            float ndl_k = dot(N_st, L_key);
            float ndl_f = dot(N_st, L_fill);
            float k_w = clamp((ndl_k + 0.48) / 1.48, 0.0, 1.0) * sss_vis;
            float f_w = clamp((ndl_f + 0.52) / 1.52, 0.0, 1.0);
            float lum_f = mix(0.62, 1.05, clamp(0.72 * k_w + 0.28 * f_w, 0.0, 1.0));
            vec3 lit_rgb = baseSrgb * lum_f;
            vec3 spec_st = vec3(0.0);
            if (u_clearcoat > 0.05) {
                float r_cc = clamp(u_clearcoat_roughness, 0.025, 0.35);
                vec3 H_cc = normalize(L_key + V_st);
                float ndh_cc = max(dot(N_st, H_cc), 0.0);
                float D_cc = D_GGX(ndh_cc, r_cc);
                float F_cc = 0.045 + 0.955 * pow(1.0 - max(dot(V_st, H_cc), 0.0), 5.0);
                float cc_key = D_cc * F_cc * max(ndl_k, 0.0) * (u_clearcoat * 0.42);
                vec3 H_cf = normalize(L_fill + V_st);
                float D_cf = D_GGX(max(dot(N_st, H_cf), 0.0), max(0.035, r_cc * 1.25));
                float cc_fill = D_cf * 0.045 * max(ndl_f, 0.0) * (u_clearcoat * 0.16);
                spec_st += vec3(1.0, 0.996, 0.992) * clamp(cc_key, 0.0, 0.85)
                         + vec3(0.98, 0.99, 1.0) * clamp(cc_fill, 0.0, 0.32);
            }
            float rim_f = pow(1.0 - NdotV_st, 3.0) * (u_rim_strength * 0.75) * smoothstep(0.04, 0.28, raw_ndv);
            outSrgb = clamp(lit_rgb + spec_st + u_rim_color * rim_f, 0.0, 1.0);
        }

        if (u_target_bgra != 0) {
            fragColor = vec4(outSrgb.b, outSrgb.g, outSrgb.r, alpha);
        } else {
            fragColor = vec4(outSrgb, alpha);
        }
        return;
    }

    if (u_shading_mode == 3) {
        // ── Phase 11 Strand-ID Marschner Studio Hair Shader (`shading_mode="studio_hair"`) ──
        // Opaque MSAA 3-tier shingled M-fluted locks + 3-channel Strand Data texture (`u_roughness_tex`):
        //   - R: per-strand tangent shift -> shatters specular bands into shimmering combed threads
        //   - G: per-strand melanin ID    -> natural +-10% warm-cool multi-tonal strand separation
        //   - B: cylindrical fiber micro-AO -> crisp grazing fiber depth without Moire aliasing
        // Seamless 3x horizontal fiber tiling via `textureGrad` (zero seam even under CLAMP_TO_EDGE!)
        if (u_opacity * v_color.a <= 0.015) {
            discard;
        }
        vec2 duv1_h = dFdx(v_uv);
        vec2 duv2_h = dFdy(v_uv);
        vec2 uv_tile = vec2(fract(v_uv.x * 3.0), clamp(v_uv.y, 0.002, 0.998));
        vec2 dtx_h = duv1_h * vec2(3.0, 1.0);
        vec2 dty_h = duv2_h * vec2(3.0, 1.0);
        float lhx = length(dtx_h);
        float lhy = length(dty_h);
        if (lhx > 0.28) {
            dtx_h *= (0.28 / lhx);
        }
        if (lhy > 0.28) {
            dty_h *= (0.28 / lhy);
        }
        vec4 albedoSample = (u_use_albedo_tex != 0) ? textureGrad(u_albedo_tex, uv_tile, dtx_h, dty_h) : vec4(1.0);
        vec3 baseSrgb = clamp(v_color.rgb * albedoSample.rgb, 0.0, 1.0);
        vec3 sData = (u_use_roughness_tex != 0) ? textureGrad(u_roughness_tex, uv_tile, dtx_h, dty_h).rgb : vec3(0.5, 0.5, 1.0);
        float alpha = clamp(u_opacity * v_color.a * albedoSample.a, 0.0, 1.0);
        if (v_color.a < 0.99 && u_use_roughness_tex != 0) {
            // Per-strand follicular feathering along the root skirt (individual strands fade at staggered heights)
            float strand_thresh = mix(0.14, 0.56, 0.62 * sData.r + 0.38 * sData.g);
            float root_mask = smoothstep(strand_thresh, min(0.99, strand_thresh + 0.48), v_color.a);
            alpha = clamp(u_opacity * albedoSample.a * root_mask, 0.0, 1.0);
        }
        if (u_alpha_pass == 1 && alpha < 0.98) {
            discard;
        }
        if (u_alpha_pass == 2 && (alpha >= 0.98 || alpha <= 0.015)) {
            discard;
        }
        if (u_alpha_pass == 0 && alpha <= 0.015) {
            discard;
        }

        float n_len_h = length(v_normal);
        vec3 N_macro = (n_len_h > 1e-4) ? (v_normal / n_len_h) : vec3(0.0, 0.0, 1.0);
        vec3 v_vec_h = u_camera_pos - v_world_pos;
        float v_len_h = length(v_vec_h);
        vec3 V_h = (v_len_h > 1e-5) ? (v_vec_h / v_len_h) : vec3(0.0, 0.0, 1.0);
        // Preserve true outward geometric normal across grazing crown & silhouette horizons!
        // (Flipping `N_macro -> -N_macro` at `raw_ndv < 0` inverted the top-back crown from `(0,+1,0)`
        // to `(0,-1,0)`, turning overhead-lit crown tops into dark discolored shadow caps!)
        float raw_ndv = dot(N_macro, V_h);

        // Screen-space strand tangent `T_hair` aligned along combed flow `+v_uv.y`
        vec3 dp1_h = dFdx(v_world_pos);
        vec3 dp2_h = dFdy(v_world_pos);
        vec3 T_hair = cross(dp2_h, N_macro) * duv1_h.y + cross(N_macro, dp1_h) * duv2_h.y;
        float t_len_h = length(T_hair);
        if (t_len_h > 1e-6) {
            T_hair /= t_len_h;
        } else {
            vec3 up_fb = (abs(N_macro.y) < 0.92) ? vec3(0.0, -1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            T_hair = normalize(up_fb - N_macro * dot(up_fb, N_macro));
        }

        // Damp normal-map perturbation smoothly near polar crown fans where `dFdx/dFdy(v_uv)` spikes
        float uv_grad_h = length(duv1_h) + length(duv2_h);
        float pole_damp_h = 1.0 - smoothstep(0.08, 0.26, uv_grad_h);

        vec3 N_h = N_macro;
        float shift_noise = 0.0;
        if (u_use_normal_tex != 0) {
            vec3 mapN_h = textureGrad(u_normal_tex, uv_tile, dtx_h, dty_h).rgb;
            N_h = perturbNormal(N_macro, v_world_pos, v_uv, mapN_h, u_normal_scale * pole_damp_h);
            T_hair = normalize(T_hair - N_macro * dot(T_hair, N_macro));
            shift_noise = (mapN_h.r - 0.5) * 0.22 * pole_damp_h;
        }

        // Reuse 3-channel Strand-ID data map (`R=tangent_shift, G=melanin_id, B=fiber_ao`)
        float strand_shift = shift_noise;
        float fiber_ao = 1.0;
        if (u_use_roughness_tex != 0) {
            strand_shift = (sData.r - 0.5) * 0.44 + shift_noise * 0.45;
            float mel_var = mix(0.91, 1.10, sData.g);
            vec3 warm_shift = mix(vec3(0.97, 0.98, 1.02), vec3(1.04, 1.00, 0.94), sData.g);
            baseSrgb = clamp(baseSrgb * mel_var * warm_shift, 0.0, 1.0);
            fiber_ao = mix(0.84, 1.04, sData.b);
        }
        float NdotV_h = max(dot(N_h, V_h), 0.04);

        vec3 L_key = normalize((u_light_count >= 1) ? u_light_dirs[0] : u_light_dir);
        vec3 L_fill = normalize((u_light_count >= 2) ? u_light_dirs[1] : vec3(-0.48, -0.22, 0.85));
        vec3 L_rim = normalize(vec3(-0.55, 0.55, -0.62));
        float shadowVis_h = sampleShadowFactor(N_h, L_key);
        float vis_h = mix(0.58, 1.0, shadowVis_h);

        // Rich multi-scattering hair diffuse (deep espresso valleys on dark hair, warm honey-amber valleys on blonde!)
        float ndl_k = dot(N_h, L_key);
        float ndl_f = dot(N_h, L_fill);
        float k_wrap = clamp((ndl_k + 0.48) / 1.48, 0.0, 1.0) * vis_h;
        float f_wrap = clamp((ndl_f + 0.54) / 1.54, 0.0, 1.0);
        float irr_h = clamp(0.68 * k_wrap + 0.24 * f_wrap + 0.08 * pow(NdotV_h, 0.65), 0.0, 1.0);
        float hair_luma = dot(baseSrgb, vec3(0.299, 0.587, 0.114));
        float light_k = smoothstep(0.30, 0.68, hair_luma);
        vec3 dark_sh = vec3(0.34, 0.28, 0.25);
        vec3 blonde_sh = vec3(0.72, 0.58, 0.36);
        vec3 hair_sh = mix(dark_sh, blonde_sh, light_k);
        vec3 hair_hi = mix(vec3(1.16, 1.11, 1.06), vec3(1.06, 1.03, 0.98), light_k);
        vec3 lit_rgb = baseSrgb * mix(hair_sh, hair_hi, smoothstep(0.02, 0.96, irr_h)) * fiber_ao;

        // Strand-broken Marschner dual-lobe specular (`R` root-shifted glint + `TRT` rich hair-colored sheen!)
        float rough_h = clamp(u_roughness, 0.20, 0.88);
        vec3 H_k = normalize(L_key + V_h);
        vec3 N_spec = normalize(mix(N_macro, N_h, 0.42));
        vec3 T1 = normalize(T_hair + N_spec * (-0.14 + strand_shift * 0.85));
        vec3 T2 = normalize(T_hair + N_spec * (0.22 + strand_shift * 1.10));
        float dotTH1 = clamp(dot(T1, H_k), -1.0, 1.0);
        float sinTH1 = sqrt(max(1e-4, 1.0 - dotTH1 * dotTH1));
        float dotTH2 = clamp(dot(T2, H_k), -1.0, 1.0);
        float sinTH2 = sqrt(max(1e-4, 1.0 - dotTH2 * dotTH2));
        float spec_gate = smoothstep(-0.18, 0.32, dot(N_macro, L_key)) * vis_h * fiber_ao;
        float p1 = mix(74.0, 22.0, rough_h);
        float p2 = mix(26.0, 8.0, rough_h);
        float dark_boost = mix(1.26, 0.48, light_k);
        vec3 spec_r = vec3(0.99, 0.96, 0.93) * pow(sinTH1, p1) * (u_specular_strength * 0.17 * dark_boost) * spec_gate;
        vec3 trt_tint = clamp(baseSrgb * 1.48 + vec3(0.06, 0.04, 0.022), 0.0, 1.0);
        vec3 spec_trt = trt_tint * pow(sinTH2, p2) * (u_specular_strength * 0.28 * mix(1.16, 0.52, light_k)) * spec_gate;

        // Silky studio rim backscatter along outer hair silhouettes
        float rim_vis = smoothstep(0.03, 0.30, abs(raw_ndv)) * (0.48 + 0.52 * clamp(dot(N_macro, L_rim) * 0.5 + 0.5, 0.0, 1.0));
        float rim_f = pow(1.0 - NdotV_h, 2.6) * (u_rim_strength * 1.15) * rim_vis;
        vec3 rim_col = mix(trt_tint, u_rim_color, 0.52);

        vec3 hair_ibl = baseSrgb * studioDiffuseIBL(N_h) * (0.040 * clamp(u_env_strength * 4.0, 0.0, 1.0)) * fiber_ao;
        vec3 outSrgb = clamp(lit_rgb + hair_ibl + spec_r + spec_trt + rim_col * rim_f, 0.0, 1.0);
        if (u_target_bgra != 0) {
            fragColor = vec4(outSrgb.b, outSrgb.g, outSrgb.r, alpha);
        } else {
            fragColor = vec4(outSrgb, alpha);
        }
        return;
    }

    if (u_shading_mode == 4) {
        // ── Phase 87 Studio Cloth & Footwear Lookdev (`shading_mode="studio_cloth"`) ──
        // Combines exact brand sRGB fidelity with:
        //   - Estevez & Kulla (Sony/Pixar OpenPBR) Charlie micro-fiber grazing sheen + Neubelt visibility
        //   - Anti-aliased procedural warp/weft/twill/fleece micro-normals with Nyquist moire fading
        //   - 16-tap rotated Vogel disk soft self-shadows (`sampleShadowFactor`)
        //   - 3-panel studio cyclorama diffuse IBL (`studioDiffuseIBL`) & shadowed inner fabric backfaces
        //   - UV-routed leather/sneaker/rubber outsole shading when `u_weave_type == 3` (`mat_legs`)
        if (u_opacity * v_color.a <= 0.004) {
            discard;
        }
        vec4 clothSample = (u_use_albedo_tex != 0) ? sampleAlbedoSafe(u_albedo_tex, v_uv) : vec4(1.0);
        vec3 baseSrgb = clamp(v_color.rgb * clothSample.rgb, 0.0, 1.0);
        float alpha = clamp(u_opacity * v_color.a * clothSample.a, 0.0, 1.0);
        if (u_alpha_pass == 1 && alpha < 0.98) {
            discard;
        }
        if (u_alpha_pass == 2 && (alpha >= 0.98 || alpha <= 0.004)) {
            discard;
        }
        if (u_alpha_pass == 0 && alpha <= 0.004) {
            discard;
        }

        float n_len_cl = length(v_normal);
        vec3 N_raw = (n_len_cl > 1e-4) ? (v_normal / n_len_cl) : vec3(0.0, 0.0, 1.0);
        vec3 v_vec_cl = u_camera_pos - v_world_pos;
        float v_len_cl = length(v_vec_cl);
        vec3 V_cl = (v_len_cl > 1e-5) ? (v_vec_cl / v_len_cl) : vec3(0.0, 0.0, 1.0);
        float raw_ndv = dot(N_raw, V_cl);
        bool is_inner_face = (raw_ndv < 0.0);
        vec3 N_base = is_inner_face ? -N_raw : N_raw;
        float n_var_cl = length(fwidth(N_raw));

        // Detect hybrid legs/footwear UV islands (`u_weave_type == 3`: pants y<=0.5, shoe upper x<=0.5 y>0.5, sole x>0.5 y>0.5)
        bool is_shoe_upper = (u_weave_type == 3) && (v_uv.y > 0.50) && (v_uv.x <= 0.50);
        bool is_shoe_sole  = (u_weave_type == 3) && (v_uv.y > 0.50) && (v_uv.x > 0.50);

        int eff_wtype = (u_weave_type == 3) ? 1 : u_weave_type;
        float eff_wstr = (is_shoe_upper || is_shoe_sole) ? (u_weave_strength * 0.25) : u_weave_strength;
        float eff_wscale = is_shoe_upper ? (u_weave_scale * 1.45) : u_weave_scale;
        vec4 w_res = evalClothWeaveNormal(N_base, v_world_pos, v_uv, eff_wscale, eff_wstr, eff_wtype);
        vec3 N_cl = w_res.xyz;
        float weave_ao = w_res.w;
        if (u_use_normal_tex != 0) {
            N_cl = perturbNormal(N_cl, v_world_pos, v_uv, texture(u_normal_tex, v_uv).rgb, u_normal_scale);
        }

        float NdotV_cl = max(dot(N_cl, V_cl), 1e-4);
        vec3 L_key = normalize((u_light_count >= 1) ? u_light_dirs[0] : u_light_dir);
        vec3 L_fill = normalize((u_light_count >= 2) ? u_light_dirs[1] : vec3(-0.48, -0.22, 0.85));
        vec3 L_bnc = normalize(vec3(0.0, -0.45, 0.89));
        vec3 L_rim = normalize(vec3(-0.55, 0.55, -0.62));

        float shadowVis_cl = sampleShadowFactor(N_cl, L_key);
        float vis_cl = mix(0.60, 1.0, shadowVis_cl);

        float ndl_k = dot(N_cl, L_key);
        float ndl_f = dot(N_cl, L_fill);
        float ndl_b = dot(N_cl, L_bnc);
        float wrap_c = clamp(u_wrap_diffuse, 0.20, 0.70);
        float k_diff = clamp((ndl_k + wrap_c) / (1.0 + wrap_c), 0.0, 1.0) * vis_cl;
        float f_diff = clamp((ndl_f + wrap_c + 0.12) / (1.12 + wrap_c), 0.0, 1.0);
        float b_diff = clamp((ndl_b + 0.50) / 1.50, 0.0, 1.0);

        float cloth_luma = dot(baseSrgb, vec3(0.299, 0.587, 0.114));
        float dark_k = clamp((0.36 - cloth_luma) / 0.28, 0.0, 1.0);
        float bright_k = clamp((cloth_luma - 0.72) / 0.24, 0.0, 1.0);

        float irr_cl = clamp(0.64 * k_diff + 0.26 * f_diff + 0.10 * b_diff, 0.0, 1.0);
        float lit_c = clamp(0.90 * irr_cl + 0.10 * pow(NdotV_cl, 0.55), 0.0, 1.0);

        // Soft luminous shadow floor (never crushes dark navy/charcoal suits, never blows out bright white shirts!)
        vec3 sh_floor = mix(vec3(0.56, 0.57, 0.62), vec3(0.46, 0.48, 0.55), dark_k);
        vec3 hi_ceil  = mix(vec3(1.04, 1.035, 1.03), vec3(0.985, 0.985, 0.985), bright_k);
        vec3 form_col = mix(sh_floor, hi_ceil, smoothstep(0.02, 0.96, lit_c));

        // 3-panel Studio Cyclorama diffuse IBL lift (subtle multi-bounce realism on shadow side)
        vec3 ibl_cl = studioDiffuseIBL(N_cl) * (0.085 + 0.045 * clamp(u_env_strength * 4.0, 0.0, 1.0)) * (1.0 - 0.55 * lit_c);
        vec3 lit_rgb = baseSrgb * (form_col + ibl_cl) * weave_ao;

        // Shadowed interior fabric lining when viewing the inside of an open cuff/armhole/hem
        if (is_inner_face) {
            lit_rgb *= 0.64;
        }

        // Toksvig curvature/crease damping so folded elbow/armpit seams stay velvety instead of flashing white!
        float crease_damp = 1.0 - smoothstep(0.08, 0.36, n_var_cl);
        float front_vis = smoothstep(0.04, 0.28, raw_ndv);

        vec3 sheen_col = vec3(0.0);
        vec3 spec_col = vec3(0.0);
        vec3 env_col = vec3(0.0);

        if (is_shoe_upper) {
            // Polished dress leather (u_clearcoat > 0.15) or matte athletic sneaker upper
            float r_sh = clamp(u_roughness * 0.55, 0.18, 0.72);
            vec3 H_k = normalize(L_key + V_cl);
            float ndh_k = max(dot(N_cl, H_k), 0.0);
            float vdh_k = max(dot(V_cl, H_k), 0.0);
            float ndl_pos = max(ndl_k, 0.0);
            float F_sh = 0.04 + 0.96 * pow(1.0 - vdh_k, 5.0);
            float sp_sh = D_GGX(ndh_k, r_sh) * F_sh * ndl_pos * vis_cl * (0.28 + 0.45 * u_clearcoat);
            spec_col = vec3(1.0, 0.99, 0.97) * clamp(sp_sh, 0.0, 0.28);
            if (u_clearcoat > 0.12) {
                float r_cc = clamp(u_clearcoat_roughness, 0.12, 0.45);
                float sp_cc = D_GGX(ndh_k, r_cc) * F_sh * ndl_pos * vis_cl * (u_clearcoat * 0.36);
                spec_col += vec3(1.0, 0.995, 0.99) * clamp(sp_cc, 0.0, 0.26);
                vec3 R_sh = reflect(-V_cl, N_cl);
                env_col = studioEnv(R_sh, r_cc) * (0.04 + 0.14 * pow(1.0 - NdotV_cl, 4.0)) * (u_clearcoat * 0.075) * vis_cl;
            }
        } else if (is_shoe_sole) {
            // Matte vulcanized rubber outsole
            vec3 H_k = normalize(L_key + V_cl);
            float ndh_k = max(dot(N_cl, H_k), 0.0);
            float sp_so = D_GGX(ndh_k, 0.84) * 0.03 * max(ndl_k, 0.0) * vis_cl;
            spec_col = vec3(0.95, 0.95, 0.97) * clamp(sp_so, 0.0, 0.04);
        } else {
            // Charlie Micro-Fiber Grazing Sheen (Estevez & Kulla / Pixar OpenPBR)
            float sh_str = clamp(u_sheen_strength, 0.0, 1.0) * (is_inner_face ? 0.20 : 1.0);
            if (sh_str > 0.001) {
                float sh_r = clamp(u_sheen_roughness, 0.16, 0.98);
                vec3 H_k = normalize(L_key + V_cl);
                float ndh_k = max(dot(N_cl, H_k), 0.0);
                float ndl_k_pos = max(ndl_k, 0.0);
                float ch_k = D_Charlie(sh_r, ndh_k) * V_Neubelt(NdotV_cl, max(ndl_k_pos, 0.05)) * ndl_k_pos * vis_cl;

                vec3 H_f = normalize(L_fill + V_cl);
                float ndh_f = max(dot(N_cl, H_f), 0.0);
                float ndl_f_pos = max(ndl_f, 0.0);
                float ch_f = D_Charlie(sh_r, ndh_f) * V_Neubelt(NdotV_cl, max(ndl_f_pos, 0.05)) * ndl_f_pos;

                // Grazing fiber silhouette catch-light from studio rim softbox
                float rim_gate = front_vis * (0.42 + 0.58 * clamp(dot(N_cl, L_rim) * 0.5 + 0.5, 0.0, 1.0));
                float graz_fib = pow(1.0 - NdotV_cl, mix(2.2, 3.6, sh_r)) * rim_gate * mix(0.45, 1.0, vis_cl);

                // Tinted velvety fiber glow: subtly picks up garment hue so sheen never looks chalky grey!
                vec3 fiber_tint = mix(clamp(baseSrgb * 1.38 + vec3(0.07), 0.0, 1.0), u_sheen_tint, 0.42);
                float sh_energy = clamp((ch_k * 0.16 + ch_f * 0.07 + graz_fib * 0.24) * sh_str * crease_damp, 0.0, 0.26);
                // Energy conservation so bright shirts never clip to flat white
                lit_rgb *= (1.0 - sh_energy * 0.34);
                sheen_col = fiber_tint * sh_energy * mix(1.0, 0.48, bright_k);
            }

            // Broad subtle yarn specular (higher on worsted wool/poplin, minimal on matte fleece)
            if (u_specular_strength > 0.01 && !is_inner_face) {
                vec3 H_k = normalize(L_key + V_cl);
                float ndh_k = max(dot(N_cl, H_k), 0.0);
                float r_cl = clamp(u_roughness + (1.0 - crease_damp) * 0.16, 0.38, 0.96);
                float sp_cl = D_GGX(ndh_k, r_cl) * 0.032 * max(ndl_k, 0.0) * vis_cl * u_specular_strength * weave_ao;
                spec_col = mix(vec3(1.0, 0.99, 0.97), baseSrgb, 0.35) * clamp(sp_cl, 0.0, 0.055);
            }

            // Subtle studio rim separation along outer key-lit cloth edge
            float rim_c = pow(1.0 - NdotV_cl, 2.8) * (u_rim_strength * 0.72) * front_vis * smoothstep(0.14, 0.62, k_diff) * crease_damp;
            env_col = mix(clamp(baseSrgb * 1.25 + vec3(0.05), 0.0, 1.0), u_rim_color, 0.45) * rim_c;
        }

        // Subtle warm fabric translucency on thin cotton/jersey edges
        vec3 cloth_sss = vec3(0.0);
        if (u_sss_strength > 0.005 && !is_shoe_upper && !is_shoe_sole && !is_inner_face) {
            float sss_t = pow(clamp(1.0 - abs(ndl_k), 0.0, 1.0), 1.7) * clamp(dot(-V_cl, L_key) * 0.5 + 0.5, 0.0, 1.0);
            cloth_sss = baseSrgb * vec3(1.08, 0.78, 0.64) * (sss_t * u_sss_strength * 0.24) * vis_cl;
        }

        vec3 outSrgb = clamp(lit_rgb + sheen_col + spec_col + env_col + cloth_sss, 0.0, 1.0);
        if (u_target_bgra != 0) {
            fragColor = vec4(outSrgb.b, outSrgb.g, outSrgb.r, alpha);
        } else {
            fragColor = vec4(outSrgb, alpha);
        }
        return;
    }

    if (u_opacity * v_color.a <= 0.004) {
        discard;
    }
    vec4 albedoSample = (u_use_albedo_tex != 0) ? texture(u_albedo_tex, v_uv) : vec4(1.0);
    float alpha = clamp(u_opacity * v_color.a * albedoSample.a, 0.0, 1.0);
    if (u_alpha_pass == 1 && alpha < 0.98) {
        discard;
    }
    if (u_alpha_pass == 2 && (alpha >= 0.98 || alpha <= 0.004)) {
        discard;
    }
    if (u_alpha_pass == 0 && alpha <= 0.004) {
        discard;
    }

    float n_len_pbr = length(v_normal);
    vec3 N = (n_len_pbr > 1e-4) ? (v_normal / n_len_pbr) : vec3(0.0, 0.0, 1.0);
    vec3 v_vec_pbr = u_camera_pos - v_world_pos;
    float v_len_pbr = length(v_vec_pbr);
    vec3 V = (v_len_pbr > 1e-5) ? (v_vec_pbr / v_len_pbr) : vec3(0.0, 0.0, 1.0);
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    if (u_use_normal_tex != 0) {
        N = perturbNormal(N, v_world_pos, v_uv, texture(u_normal_tex, v_uv).rgb, u_normal_scale);
    }
    float NdotV = max(dot(N, V), 1e-4);

    float rough = u_roughness;
    float metal = u_metallic;
    if (u_use_mr_tex != 0) {
        vec4 mr = texture(u_mr_tex, v_uv);
        rough *= mr.g;
        metal *= mr.b;
    }
    if (u_use_roughness_tex != 0) {
        rough *= texture(u_roughness_tex, v_uv).r;
    }
    if (u_use_metallic_tex != 0) {
        metal *= texture(u_metallic_tex, v_uv).r;
    }
    rough = clamp(rough, 0.04, 1.0);
    metal = clamp(metal, 0.0, 1.0);

    float spec_str = u_specular_strength;
    float wrap = u_wrap_diffuse * (1.0 - metal);
    float cc_w = clamp(u_clearcoat, 0.0, 1.0);
    float cc_r = clamp(u_clearcoat_roughness, 0.04, 1.0);

    vec3 baseSrgb = clamp(v_color.rgb * albedoSample.rgb, 0.0, 1.0);
    vec3 baseLinear = pow(baseSrgb, vec3(2.2));
    bool is_cut_interior = (u_clip_enabled != 0 && u_is_backface < 0.5 && !gl_FrontFacing);
    if (is_cut_interior) {
        baseLinear *= 0.52;
        spec_str *= 0.25;
        cc_w *= 0.15;
    }
    vec3 F0 = mix(vec3(0.04), baseLinear, metal);
    vec3 diffColor = baseLinear * (1.0 - metal);

    vec3 diffuseAcc = vec3(0.0);
    vec3 specAcc = vec3(0.0);
    vec3 ccAcc = vec3(0.0);

    vec3 L1 = normalize(u_light_dir);
    if (u_light_count >= 1 && u_light_types[0] == 0) {
        L1 = normalize(u_light_dirs[0]);
    }
    float shadowVis = sampleShadowFactor(N, L1);

    if (u_light_count <= 1) {
        vec3 C_use = (u_light_count == 1) ? (u_light_colors[0] * u_light_intensities[0]) : u_light_color;
        evalLight(L1, C_use * 1.4 * shadowVis, N, V, NdotV, diffColor, F0, rough, metal, wrap, spec_str, cc_w, cc_r, diffuseAcc, specAcc, ccAcc);

        // Soft studio fill light
        vec3 L2 = normalize(vec3(-L1.x * 0.75 + 0.2, 0.4, -L1.z * 0.6 - 0.3));
        evalLight(L2, vec3(0.65, 0.75, 0.95) * 0.65, N, V, NdotV, diffColor, F0, rough, metal, wrap, spec_str * 0.75, cc_w * 0.5, cc_r, diffuseAcc, specAcc, ccAcc);
    } else {
        int count = min(u_light_count, 4);
        for (int i = 0; i < count; ++i) {
            vec3 L_vec;
            float atten = 1.0;
            if (u_light_types[i] == 1) {
                vec3 toL = u_light_positions[i] - v_world_pos;
                float dist = length(toL);
                L_vec = toL / max(dist, 1e-4);
                float rng = max(u_light_ranges[i], 1.0);
                float falloff = clamp(1.0 - dist / rng, 0.0, 1.0);
                atten = falloff * falloff;
            } else {
                L_vec = normalize(u_light_dirs[i]);
            }
            float vis = (i == 0 && u_light_types[0] == 0) ? shadowVis : 1.0;
            vec3 rad = u_light_colors[i] * u_light_intensities[i] * atten * 1.4 * vis;
            evalLight(L_vec, rad, N, V, NdotV, diffColor, F0, rough, metal, wrap, spec_str, cc_w, cc_r, diffuseAcc, specAcc, ccAcc);
        }
    }

    // Opt-in Subsurface Red Tissue Scatter (disabled on matte/ceramic/metal/generic materials)
    vec3 sssBleed = vec3(0.0);
    if (u_sss_strength > 0.001) {
        float sssNdotL = max(dot(-V, L1), 0.0);
        float sssTrans = pow(sssNdotL, 3.5) * max(wrap, 0.25) * (1.0 - metal);
        sssBleed = baseLinear * vec3(1.4, 0.45, 0.25) * sssTrans * u_sss_strength * 1.6;
    }
    vec3 diffuseTotal = diffuseAcc + sssBleed;

    // Optional physical clearcoat Fresnel sheen
    if (cc_w > 0.001) {
        ccAcc += vec3(0.35) * pow(1.0 - NdotV, 5.0) * cc_w;
    }
    vec3 specTotal = specAcc + ccAcc;

    // Analytical studio environment reflection
    vec3 R = reflect(-V, N);
    vec3 envRadiance = studioEnv(R, rough);
    vec3 F_env = F_Schlick(F0, NdotV);
    vec3 envSpec = envRadiance * F_env * (1.0 - rough * 0.40) * u_env_strength * spec_str * 1.35;

    // Hemispherical ambient & cavity occlusion
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    float cavityAO = clamp(pow(hemi, 0.32) * 0.88 + 0.12, 0.55, 1.0);
    vec3 skyCol = vec3(0.48, 0.54, 0.68);
    vec3 gndCol = vec3(0.20, 0.22, 0.26);
    vec3 ambientIrr = mix(gndCol, skyCol, hemi) * (u_ambient * 2.2 + 0.25) * cavityAO;
    vec3 ambient = ambientIrr * diffColor;

    // Rim lighting
    vec3 L3 = normalize(vec3(-L1.x * 0.3, 0.75, -L1.z + 0.7));
    float NdotL3 = max(dot(N, L3), 0.0);
    float rimFactor = pow(1.0 - NdotV, 3.5);
    vec3 rimCol = (u_rim_strength > 0.0) ? (u_rim_color * (1.0 - metal) + F0 * metal) : vec3(0.0);
    vec3 rim = u_rim_strength * rimFactor * rimCol * (0.8 + 0.4 * NdotL3);

    vec3 emissiveTerm = pow(clamp(u_emissive, 0.0, 1.0), vec3(2.2)) * max(u_emissive_strength, 0.0);

    vec3 glassExtra = vec3(0.0);
    vec3 totalLinear;

    if (u_is_backface > 0.5) {
        vec3 backGem = baseLinear * 0.25;
        totalLinear = ambient * 0.85 + diffuseTotal * 0.45 + backGem + emissiveTerm * 0.5;
        alpha *= 0.65;
    } else {
        float eff_base_op = min(u_base_opacity, v_color.a);
        if (eff_base_op < 0.95) {
            diffuseTotal *= mix(0.55, 0.90, eff_base_op);
            float glassFresnel = pow(1.0 - NdotV, 3.2);
            float fadeFactor = clamp(u_opacity / max(1e-3, u_base_opacity), 0.0, 1.0);
            vec3 gemTransmission = baseLinear * mix(0.30, 0.75, eff_base_op);
            glassExtra = (gemTransmission + vec3(0.72, 0.88, 1.0) * glassFresnel * 0.85) * fadeFactor;
            rim *= 0.60;
            float rim_boost = 0.22 * smoothstep(0.0, 0.15, alpha);
            alpha = mix(alpha * 0.78, min(1.0, alpha * 1.45 + rim_boost), glassFresnel);
        }
        totalLinear = ambient + diffuseTotal + specTotal + envSpec + rim + glassExtra + emissiveTerm;
    }

    if (u_fog_enabled != 0) {
        float view_dist = length(u_camera_pos - v_world_pos);
        float fog_d = max(0.0, view_dist - u_fog_start);
        float fog_f = clamp(1.0 - exp(-fog_d * u_fog_density), 0.0, 0.92);
        vec3 fog_lin = pow(clamp(u_fog_color, 0.0, 1.0), vec3(2.2)) / 1.30;
        totalLinear = mix(totalLinear, fog_lin, fog_f);
    }

    if (u_clip_enabled != 0 && u_clip_rim_width > 0.001 && clip_dist < u_clip_rim_width) {
        float rim_band = smoothstep(u_clip_rim_width, 0.0, clip_dist);
        vec3 cut_lin = pow(clamp(u_clip_rim_color, 0.0, 1.0), vec3(2.2));
        totalLinear = mix(totalLinear, cut_lin * 1.15, rim_band * 0.85);
    }

    vec3 exposed = totalLinear * 1.30;
    vec3 toneMapped;
    if (u_tone_map != 0) {
        toneMapped = ACESFilm(exposed);
    } else {
        // Gentle specular shoulder only above 0.85 so highlights keep gradation before 8-bit Skia readback
        vec3 over = max(exposed - vec3(0.85), vec3(0.0));
        toneMapped = min(exposed, vec3(0.85)) + 0.15 * tanh(over / 0.15);
    }
    vec3 srgbColor = pow(clamp(toneMapped, 0.0, 1.0), vec3(1.0 / 2.2));

    if (u_target_bgra != 0) {
        fragColor = vec4(srgbColor.b, srgbColor.g, srgbColor.r, alpha);
    } else {
        fragColor = vec4(srgbColor, alpha);
    }
}
"""
