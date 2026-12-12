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
    ivec4 fine;
    uvec4 finer_tiles[8];
};

layout(location = 0) in vec3 rel_pos;
layout(location = 1) in vec3 albedo;
layout(location = 2) in vec3 normal;
layout(location = 3) in float shade;
layout(location = 4) flat in float valid;
layout(location = 5) flat in vec2 window;
layout(location = 6) flat in float water;
layout(location = 7) in vec3 sky_light;

layout(location = 0) out vec4 out_color;

#include <distantsunrises:far_fog.glsl>

void main() {
    // A wall or top over a missing or stale sample, or inside the finer level's hole.
    if (valid < 0.5) discard;

    vec3 l = normalize(sun.xyz);
    float light = 1.0;
    vec3 base = albedo;
    if (misc.x != 0.0 && water < 0.5) {
        // Walls: per-face shading (+-z 0.8, +-x 0.6). Tops: sun on the slope against flat ground
        // (flat stays 1, as on the LOD quads), and bare rock where it gets steep.
        light = shade;
        if (shade > 0.99) {
            vec3 n = normalize(normal);
            light = clamp(1.0 + 0.6 * (dot(n, l) - l.y), 0.55, 1.1);
            base = mix(base, vec3(0.46, 0.45, 0.44), smoothstep(0.3, 0.55, 1.0 - n.y));
        }
    }
    float d = length(rel_pos.xz);
    // Under a shader pack: nothing past its DH far plane (its depth maths breaks there).
    if (misc.w > 0.0 && d > misc.w) discard;
    vec3 rgb = base * sky_light * light;
    if (water > 0.5) {
        // A sky sheen on water seen at a grazing angle.
        vec3 v = normalize(rel_pos);
        float fresnel = pow(1.0 - abs(v.y), 5.0);
        rgb = mix(rgb, fog.rgb, 0.35 * fresnel);
    }
    // Height fog from the camera out, as on the LOD quads (no seam between them): distance
    // haze that thickens towards the horizon. (Gating it to the outer part of the ring's range,
    // which reaches ~100k blocks, left everything in view unhazed.)
    rgb = apply_far_fog(rgb, rel_pos, cam.x, fog.w, sun.w, fog.rgb,
        l, misc.y * smoothstep(cam.z, cam.z * 1.5, d));
    out_color = vec4(max(rgb, vec3(0.0)), 1.0);
}
