#version 450
// Far ring water surface: the water's colour at vanilla's alpha (180/255) over the sea floor the
// opaque pass draws, as the LOD's own water quads draw (same translucent stage and blend).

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
layout(location = 2) flat in float valid;
layout(location = 3) flat in float floor_depth;
layout(location = 4) flat in uint kind;
layout(location = 5) in vec3 sky_light;

uniform sampler2D FarTex;

layout(location = 0) out vec4 out_color;

#include <distantsunrises:far_fog.glsl>

const float ALPHA = 180.0 / 255.0;

void main() {
    if (valid < 0.5) discard;
    // Vanilla's (or the LOD's) own water inside its square: exactly where the LOD quads' stops.
    if (blend.z > 0.0 && max(abs(rel_pos.x), abs(rel_pos.z)) < blend.z) discard;
    vec3 rgb = albedo * sky_light;
    float d = length(rel_pos.xz);
    rgb = apply_far_fog(rgb, rel_pos, cam.x, fog.w, sun.w, fog.rgb,
        normalize(sun.xyz), misc.y * smoothstep(cam.z, cam.z * 1.5, d), blend.z);
    out_color = vec4(max(rgb, vec3(0.0)), ALPHA);
}
