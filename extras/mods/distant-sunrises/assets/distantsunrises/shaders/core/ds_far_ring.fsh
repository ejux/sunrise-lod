#version 450
// Far ring shading: soft sun and sky light on the clipmap's slopes, cavity occlusion, and
// exponential height fog whose scattering takes the sky's colour (and the sun's, towards it).

layout(std140) uniform FarFrame {
    mat4 view_proj;
    vec4 cam;
    vec4 fog;
    vec4 sun;
    vec4 misc;
};

layout(std140) uniform FarLevel {
    ivec4 slots;
    vec4 origin;
    vec4 hole;
    vec4 blend;
};

layout(location = 0) in vec3 rel_pos;
layout(location = 1) in vec3 albedo;
layout(location = 2) in vec3 normal;
layout(location = 3) in float ao;
layout(location = 4) in float valid;
layout(location = 5) in vec2 window;
layout(location = 6) in float water;
layout(location = 7) in vec3 sky_light;

layout(location = 0) out vec4 out_color;

#include <distantsunrises:far_fog.glsl>

const float BAYER_4X4[16] = float[16](
    0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
   12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
    3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
   15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
);

void main() {
    // A triangle touching a missing or stale sample.
    if (valid < 0.999) discard;
    if (hole.x <= hole.z && all(greaterThan(window, hole.xy)) && all(lessThan(window, hole.zw))) {
        discard;
    }
    // Dithered in over the real LOD's edge (the LOD dithers out over the same band).
    float d = length(rel_pos.xz);
    float fade_in = smoothstep(cam.z * blend.x, cam.z * blend.y, d);
    if (fade_in < 1.0) {
        ivec2 b = ivec2(gl_FragCoord.xy) & 3;
        if (fade_in <= BAYER_4X4[(b.y << 2) | b.x] + 0.001) discard;
    }

    vec3 n = normalize(normal);
    vec3 l = normalize(sun.xyz);
    float light = 1.0;
    if (misc.x != 0.0 && water < 0.5) {
        // Soft (wrapped) sun on the slope relative to flat ground, so flat land matches the LOD's
        // top faces; sky light from above; cavity occlusion.
        float wrap_n = clamp((dot(n, l) + 0.4) / 1.4, 0.0, 1.0);
        float wrap_up = max((l.y + 0.4) / 1.4, 0.2);
        float sunlit = clamp(wrap_n / wrap_up, 0.45, 1.3);
        float skylit = 0.75 + 0.25 * n.y;
        light = mix(skylit, sunlit, 0.7) * ao;
    }
    vec3 rgb = albedo * sky_light * light;
    if (water > 0.5) {
        // A sky sheen on water seen at a grazing angle.
        vec3 v = normalize(rel_pos);
        float fresnel = pow(1.0 - abs(v.y), 5.0);
        rgb = mix(rgb, fog.rgb, 0.35 * fresnel);
    }
    rgb = apply_far_fog(rgb, rel_pos, cam.x, fog.w, sun.w, fog.rgb,
        l, misc.y * smoothstep(cam.z, cam.z * 1.5, d));
    out_color = vec4(max(rgb, vec3(0.0)), 1.0);
}
