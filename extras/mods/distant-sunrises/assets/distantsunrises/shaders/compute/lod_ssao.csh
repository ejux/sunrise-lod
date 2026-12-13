#version 450
// Half-resolution ambient occlusion of LOD terrain from the opaque world depth
// (`render_bridge::setup_compute`); `core/lod_ssao_apply` multiplies it in before translucent LODs.
// Depth is reversed over an infinite far plane: view depth = near / depth.
layout(local_size_x = 8, local_size_y = 8) in;

layout(std140) uniform SsaoParams {
    vec4 proj;   // x: projection[0][0], y: projection[1][1], z: near plane, w: vanilla clip distance
    ivec4 size;  // xy: SSAO size, zw: window size
};
uniform sampler2D WorldDepthTex;
layout(r32f) uniform writeonly image2D SsaoOut;

const float RADIUS = 4.0;     // blocks
const float STRENGTH = 0.6;

vec3 view_pos(ivec2 px) {
    float depth = texelFetch(WorldDepthTex, clamp(px, ivec2(0), size.zw - 1), 0).r;
    float z = depth > 0.0 ? proj.z / depth : 1e9;
    vec2 ndc = (vec2(px) + 0.5) / vec2(size.zw) * 2.0 - 1.0;
    return vec3(ndc.x * z / proj.x, ndc.y * z / proj.y, z);
}

void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(at, size.xy))) return;
    ivec2 full = at * 2;
    vec3 p = view_pos(full);
    float ao = 1.0;
    // Only LOD pixels (past vanilla's terrain), never the sky.
    if (p.z < 1e8 && p.z > proj.w) {
        float r_px = clamp(RADIUS * proj.x * 0.5 * float(size.z) / p.z, 2.0, 32.0);
        float occ = 0.0;
        for (int i = 0; i < 8; i++) {
            float a = float(i) * 0.785398 + 0.39;
            float rr = r_px * (0.5 + 0.5 * float(i & 1));
            vec3 s = view_pos(full + ivec2(round(vec2(cos(a), sin(a)) * rr)));
            float dz = p.z - s.z;
            occ += clamp(dz / RADIUS, 0.0, 1.0) * (1.0 - smoothstep(RADIUS, 3.0 * RADIUS, dz));
        }
        ao = 1.0 - STRENGTH * occ / 8.0;
    }
    imageStore(SsaoOut, at, vec4(ao, 0.0, 0.0, 1.0));
}
