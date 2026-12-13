#version 450
// Far ring shading: soft sun and sky light on the clipmap's slopes, cavity occlusion, and
// exponential height fog whose scattering takes the sky's colour (and the sun's, towards it).

layout(std140) uniform FarFrame {
    mat4 view_proj;
    vec4 cam;
    vec4 fog;
    vec4 sun;
    vec4 misc;
    vec4 cam_xz;
    uvec4 vdrawn[52];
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
layout(location = 1) flat in vec3 albedo;
layout(location = 2) in vec3 normal;
layout(location = 3) in float shade;
layout(location = 4) flat in float valid;
layout(location = 5) flat in vec2 window;
layout(location = 6) flat in float water;
layout(location = 7) in vec3 sky_light;
layout(location = 8) in vec2 tex;
layout(location = 9) flat in uint kind;
layout(location = 10) in float block_y;

uniform sampler2D FarTex;

layout(location = 0) out vec4 out_color;

#include <distantsunrises:far_fog.glsl>

void main() {
    // A wall or top over a missing or stale sample, or inside the finer level's hole.
    if (valid < 0.5) discard;

    vec3 l = normalize(sun.xyz);
    float light = 1.0;
    if (misc.x != 0.0) {
        // Per-face shading (top 1, +-z 0.8, +-x 0.6) and per-cell grain; sky light for the time.
        light = shade;
    }
    float d = length(rel_pos.xz);
    // Under a shader pack: nothing past its DH far plane (its depth maths breaks there).
    if (misc.w > 0.0 && d > misc.w) discard;
    vec3 base = albedo;
    int k = int(min(kind, 15u)) * 16;
    // A sea floor: its block's own colour (the sample carries what vanilla shows from above),
    // dimmed one sky level per block of water as vanilla's light does.
    // Everything under sea level is under water (dry ring cells never sit below it): walls too.
    if (water > 0.5) base = blend.w > 0.5 ? texelFetch(FarTex, ivec2(k, 32), 0).rgb : albedo * 0.5;
    float s = clamp(1.0 - (63.0 - block_y) / 15.0, 0.0, 1.0);
    float sea_dim = s / (4.0 - 3.0 * s);
    if (blend.w > 0.5) {
        // One 16 px block texture per block, as Minecraft; far away it fades to the flat colour
        // (no shimmer). Tops and leaves keep the cell's colour and take the texture's detail;
        // walls show the side block in its own colours (dirt under grass, stone, sand...).
        vec2 t = tex * 16.0;
        float far_mix = smoothstep(1.0, 3.0, max(length(dFdx(t)), length(dFdy(t))));
        ivec2 txy = ivec2(fract(tex) * 16.0) & 15;
        bool top = shade > 0.99;
        if (!top) txy.y = 15 - txy.y;
        // Leaves and logs (kind 9, `tree_lod`) keep their own colour on every face.
        if (top || kind == 8u || kind == 9u) {
            float detail = texelFetch(FarTex, ivec2(k, 0) + txy, 0).r * 2.0;
            base = base * mix(detail, 1.0, far_mix);
        } else {
            vec3 side = texelFetch(FarTex, ivec2(k, 16) + txy, 0).rgb;
            vec3 mean = texelFetch(FarTex, ivec2(k, 32), 0).rgb;
            base = mix(side, mean, far_mix);
        }
    }
    vec3 rgb = base * sky_light * light * sea_dim;
    // Height fog from the camera out, as on the LOD quads (no seam between them): distance
    // haze that thickens towards the horizon. (Gating it to the outer part of the ring's range,
    // which reaches ~100k blocks, left everything in view unhazed.)
    // Under the sea the water surface stands in front: haze as at the surface (height fog would
    // thicken with depth and lighten the floor through it).
    vec3 fog_pos = vec3(rel_pos.x, max(rel_pos.y, rel_pos.y + (63.0 - block_y)), rel_pos.z);
    rgb = apply_far_fog(rgb, fog_pos, cam.x, fog.w, sun.w, fog.rgb,
        l, misc.y * smoothstep(cam.z, cam.z * 1.5, d), blend.z);
    out_color = vec4(max(rgb, vec3(0.0)), 1.0);
}
