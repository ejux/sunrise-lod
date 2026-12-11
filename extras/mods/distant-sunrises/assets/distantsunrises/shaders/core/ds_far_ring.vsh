#version 450
// Far ring (`far_ring.rs`): one level of the seed clipmap, pulled from its toroidal sample ring.
// Vertex = window sample (u, v) = (index % 511, index / 511); slot = (origin_slot + (u, v)) % 511.
// Sample words: x = height (16 bits, (h + 128) * 8) | tag << 16 (low bytes of i, j);
// y = rgb | flags << 24 (1 valid, 2 water, 4 real LOD, 8 canopy).

layout(std140) uniform FarFrame {
    mat4 view_proj;   // camera-relative, jittered
    vec4 cam;         // x: camera y, y: near plane, z: LOD reach (blocks), w: curvature 1/(2R)
    vec4 fog;         // rgb: fog colour, w: height fog density at sea level (1/blocks)
    vec4 sun;         // xyz: direction to the sun, w: height fog falloff (1/blocks)
    vec4 misc;        // x: shading on, y: sun glow strength
};

layout(std140) uniform FarLevel {
    ivec4 slots;      // xy: ring slot of window sample (0, 0); zw: low byte of its sample i, j
    vec4 origin;      // xy: window sample (0, 0) minus the camera (blocks, x/z); z: spacing; w: level
    vec4 hole;        // window-space rectangle the finer level draws (x0, z0, x1, z1); x0 > x1: none
    vec4 blend;       // x: LOD reach factor where the ring starts, y: where it is fully in
};

layout(std430) readonly buffer FarSamples { uvec2 samples[]; };
uniform sampler2D Lightmap;

layout(location = 0) out vec3 rel_pos;
layout(location = 1) out vec3 albedo;
layout(location = 2) out vec3 normal;
layout(location = 3) out float ao;
layout(location = 4) out float valid;
layout(location = 5) out vec2 window;
layout(location = 6) out float water;
layout(location = 7) out vec3 sky_light;

const int SIDE = 511;

uvec2 fetch(ivec2 uv) {
    ivec2 slot = (slots.xy + uv) % SIDE;
    return samples[slot.y * SIDE + slot.x];
}

bool usable(uvec2 s, ivec2 uv) {
    uint tag = s.x >> 16;
    uint want = (uint(slots.z + uv.x) & 255u) | ((uint(slots.w + uv.y) & 255u) << 8);
    return ((s.y >> 24) & 1u) != 0u && tag == want;
}

float height_of(uvec2 s) {
    return float(s.x & 0xFFFFu) / 8.0 - 128.0;
}

// Neighbour height, or `fallback` off the window or where not loaded.
float neighbour(ivec2 uv, float fallback) {
    if (any(lessThan(uv, ivec2(0))) || any(greaterThan(uv, ivec2(SIDE - 1)))) return fallback;
    uvec2 s = fetch(uv);
    return usable(s, uv) ? height_of(s) : fallback;
}

void main() {
    int index = gl_VertexIndex;
    ivec2 uv = ivec2(index % SIDE, index / SIDE);
    uvec2 s = fetch(uv);
    bool ok = usable(s, uv);
    float h = ok ? height_of(s) : 0.0;
    uint flags = s.y >> 24;
    float spacing = origin.z;

    vec2 xz = origin.xy + vec2(uv) * spacing;
    float drop = cam.w * dot(xz, xz);
    // About a block under the real LOD, so the LOD wins wherever both draw.
    vec3 world = vec3(xz.x, h - cam.x - 1.0 - drop, xz.y);

    vec3 n = vec3(0.0, 1.0, 0.0);
    float occlusion = 1.0;
    if (ok && (flags & 2u) == 0u) {
        float l = neighbour(uv - ivec2(1, 0), h), r = neighbour(uv + ivec2(1, 0), h);
        float d = neighbour(uv - ivec2(0, 1), h), u = neighbour(uv + ivec2(0, 1), h);
        n = normalize(vec3(l - r, 2.0 * spacing, d - u));
        // Cavities darken: how far the surrounding ring two samples out rises above this one,
        // against the distance to it.
        float around = 0.25 * (neighbour(uv - ivec2(2, 0), h) + neighbour(uv + ivec2(2, 0), h)
            + neighbour(uv - ivec2(0, 2), h) + neighbour(uv + ivec2(0, 2), h));
        occlusion = clamp(1.0 - 1.5 * (around - h) / (2.0 * spacing), 0.55, 1.0);
    }

    vec4 clip = view_proj * vec4(world, 1.0);
    clip.z = cam.y; // reversed depth over an infinite far plane: depth = near / w
    gl_Position = clip;

    rel_pos = world;
    albedo = vec3(float(s.y & 0xFFu), float((s.y >> 8) & 0xFFu), float((s.y >> 16) & 0xFFu)) / 255.0;
    normal = n;
    ao = occlusion;
    valid = ok ? 1.0 : 0.0;
    window = vec2(uv);
    water = (flags & 2u) != 0u ? 1.0 : 0.0;
    sky_light = textureLod(Lightmap, vec2(0.5, 15.5) / 16.0, 0.0).rgb;
}
