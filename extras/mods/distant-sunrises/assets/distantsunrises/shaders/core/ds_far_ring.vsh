#version 450
// Far ring (`far_ring.rs`): one level of the seed clipmap, pulled from its toroidal sample ring.
// Cells, not a smooth surface: each window sample (u, v) is a flat box top of one spacing across,
// plus a wall to its +u and +v neighbour. Vertex id = cell * 12 + part * 4 + corner, with cell =
// v * 511 + u, part 0 top / 1 wall towards +u / 2 wall towards +v; slot = (origin_slot + (u, v)) % 511.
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
layout(location = 1) flat out vec3 albedo;
layout(location = 2) out vec3 normal;
layout(location = 3) out float shade;
layout(location = 4) flat out float valid;
layout(location = 5) flat out vec2 window;
layout(location = 6) flat out float water;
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

float hash(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(origin.w) * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float((h ^ (h >> 16)) & 0xFFFFu) / 65535.0;
}

void main() {
    int vi = gl_VertexIndex;
    int cell = vi / 12;
    int part = (vi % 12) / 4;
    int corner = vi % 4;
    ivec2 uv = ivec2(cell % SIDE, cell / SIDE);
    ivec2 other = part == 1 ? uv + ivec2(1, 0) : (part == 2 ? uv + ivec2(0, 1) : uv);
    uvec2 s = fetch(uv);
    bool ok = usable(s, uv);
    float h = ok ? height_of(s) : 0.0;
    float spacing = origin.z;
    uint flags = s.y >> 24;

    float h2 = h;
    bool both = ok;
    if (part != 0) {
        bool inside = all(lessThan(other, ivec2(SIDE)));
        uvec2 t = inside ? fetch(other) : s;
        both = ok && inside && usable(t, other);
        h2 = both ? height_of(t) : h;
        // Walls only for real cliffs: a step under a third of the cell is hidden by the overlap,
        // and the per-cell canopy raise would otherwise grow a picket fence of walls.
        if (abs(h2 - h) < max(0.35 * spacing, 0.01)) both = false;
    }

    // Corner position in cell units from the sample centre.
    vec2 c;
    float y;
    vec3 n = vec3(0.0, 1.0, 0.0);
    // The wall belongs to the higher cell's colour; the lower one shows through it.
    uvec2 colour_from = s;
    if (part == 0) {
        c = vec2(float(corner & 1), float(corner >> 1)) - 0.5;
        y = h;
    } else {
        float lo = min(h, h2), hi = max(h, h2);
        float along = float(corner & 1) - 0.5;
        y = (corner >> 1) == 1 ? hi : lo;
        if (part == 1) {
            c = vec2(0.5, along);
            n = vec3(h > h2 ? 1.0 : -1.0, 0.0, 0.0);
        } else {
            c = vec2(along, 0.5);
            n = vec3(0.0, 0.0, h > h2 ? 1.0 : -1.0);
        }
        if (h2 > h && both) colour_from = fetch(other);
    }
    // A hair outward so neighbouring boxes overlap instead of leaving pinholes.
    c *= 1.0 + 0.004;

    vec2 xz = origin.xy + (vec2(uv) + c) * spacing;
    float drop = cam.w * dot(xz, xz);
    // About a block under the real LOD, so the LOD wins wherever both draw.
    vec3 world = vec3(xz.x, y - cam.x - 1.0 - drop, xz.y);

    vec4 clip = view_proj * vec4(world, 1.0);
    clip.z = cam.y; // reversed depth over an infinite far plane: depth = near / w
    gl_Position = clip;

    float face = part == 0 ? 1.0 : (part == 1 ? 0.6 : 0.8);
    // A few percent of brightness per cell, so flat colour reads as ground, fading with range.
    float dist = length(xz);
    float grain = (hash(uv + ivec2(slots.zw) ) - 0.5) * 0.10 * (1.0 - smoothstep(2000.0, 20000.0, dist));

    rel_pos = world;
    albedo = vec3(float(colour_from.y & 0xFFu), float((colour_from.y >> 8) & 0xFFu),
        float((colour_from.y >> 16) & 0xFFu)) / 255.0;
    normal = n;
    shade = face * (1.0 + grain);
    valid = (part == 0 ? ok : both) ? 1.0 : 0.0;
    window = vec2(uv);
    water = (flags & 2u) != 0u && part == 0 ? 1.0 : 0.0;
    sky_light = textureLod(Lightmap, vec2(0.5, 15.5) / 16.0, 0.0).rgb;
}
