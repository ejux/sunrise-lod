#version 450
// Per section slot: selection, culling and opaque commands; translucent items.
// Octree section selection and indirect commands (`render_bridge::setup_compute`), one compute
// pass: lod_reset, lod_select, then with translucent ordering lod_scan, lod_scatter, lod_place.
// Blocks: `render_bridge::select_layout` (lod_scatter and lod_place leave out Ctrl).
layout(local_size_x = 64) in;

layout(std140) uniform SelectParams {
    ivec4 cam_base;   // camera block position >> 5
    vec4 cam_sub;     // xyz: camera minus cam_base * 32; w: LOD render distance (blocks)
    vec4 split;       // refine distance (blocks) for detail 1..4
    uvec4 misc;       // x: section high-water, y: 1 = compact commands, z: 1 = sort translucent, w: first translucent command
    vec4 planes[4];   // camera-relative frustum side planes, inside where dot(p, (x, 1)) >= 0
};
// `gpu_arena::section_record`, 15 words per slot.
layout(std430) readonly buffer Sections { uint sections[]; };
// `gpu_arena::NodeKind` per hierarchy node.
layout(std430) readonly buffer Nodes { uint nodes[]; };
// Indexed indirect commands, 5 words each: opaque (6 per slot), then translucent from misc.w.
layout(std430) buffer Cmds { uint cmds[]; };
// 0: opaque commands, 1: translucent commands, 2: translucent items, 3..5: lod_scatter / lod_place dispatch.
layout(std430) buffer Ctrl { uint ctrl[]; };
// Sort buckets: 0..4095 counts then offsets, 4096..8191 cursors (then bucket ends), 8192 item count.
layout(std430) buffer Hist { uint hist[]; };
// Translucent items `bucket << 20 | slot`: unsorted from 0, by bucket from misc.w / 6.
layout(std430) buffer Items { uint items[]; };

const uint BUCKETS = 4096u;
const uint MAX_QUADS = 65536u;   // render_bridge::MAX_QUADS_PER_COMMAND

void write_cmd(uint at, uint quads, uint first_quad) {
    cmds[at * 5u] = quads * 6u;
    cmds[at * 5u + 1u] = quads == 0u ? 0u : 1u;
    cmds[at * 5u + 2u] = 0u;
    cmds[at * 5u + 3u] = first_quad * 4u;   // base vertex
    cmds[at * 5u + 4u] = 0u;
}

uint translucent_first(uint r) {
    uint opaque = 0u;
    for (uint i = 0u; i < 3u; i++) {
        uint w = sections[r + 11u + i];
        opaque += (w & 0xFFFFu) + (w >> 16);
    }
    return sections[r + 5u] + opaque;
}

// Both commands of a translucent section (the second for quads past MAX_QUADS).
void write_translucent(uint at, uint slot) {
    uint r = slot * 15u;
    uint n = sections[r + 14u];
    uint first = translucent_first(r);
    uint n0 = min(n, MAX_QUADS);
    write_cmd(misc.w + at, n0, first);
    write_cmd(misc.w + at + 1u, min(n - n0, MAX_QUADS), first + n0);
}

vec3 box_rel(ivec3 pos, uint level) {
    return vec3(pos * int(32u << level) - cam_base.xyz * 32) - cam_sub.xyz;
}

float box_distance(vec3 lo, vec3 hi) {
    vec3 d = max(max(lo, -hi), vec3(0.0));
    return length(d);
}

// CPU reference: gpu_arena::wants_refine.
bool refine(ivec3 pos, uint level) {
    if (level == 0u) return false;
    vec3 lo = box_rel(pos, level);
    float s = split[min(level, 4u) - 1u];
    return box_distance(lo, lo + float(32u << level)) < s;
}

// CPU reference: gpu_arena::section_drawn.
bool selected(uint r, ivec3 pos, uint level) {
    for (uint k = 1u; k <= 4u; k++) {
        uint node = sections[r + 6u + k];
        if (node == 0xFFFFFFFFu) break;
        uint kind = nodes[node];
        ivec3 up = ivec3(pos.x >> k, pos.y >> k, pos.z >> k);
        if (kind == 3u) return false;
        // Leaves (a child missing) refine too where the metric asks: their children draw and
        // the far ring shows through the gaps, not the leaf's coarse voxels by the camera.
        if ((kind == 1u || kind == 2u) && !refine(up, level + k)) return false;
    }
    uint kind = nodes[sections[r + 6u]];
    if (kind == 3u) return false;
    if (kind == 1u || kind == 2u) return !refine(pos, level);
    return true;
}

void main() {
    uint s = gl_GlobalInvocationID.x;
    if (s >= misc.x) return;
    uint r = s * 15u;
    uint w3 = sections[r + 3u];
    uint level = w3 & 0xFFu;
    bool draw = level != 7u;
    vec3 lo = vec3(0.0), hi = vec3(0.0);
    if (draw) {
        ivec3 pos = ivec3(sections[r], sections[r + 1u], sections[r + 2u]);
        float scale = float(1u << level);
        uint a0 = w3 >> 8, a1 = sections[r + 4u];
        vec3 base = box_rel(pos, level);
        lo = base + vec3(a0 & 63u, (a0 >> 6) & 63u, (a0 >> 12) & 63u) * scale;
        hi = base + vec3(a1 & 63u, (a1 >> 6) & 63u, (a1 >> 12) & 63u) * scale;
        draw = selected(r, pos, level)
            && length(max(max(lo.xz, -hi.xz), vec2(0.0))) <= cam_sub.w;
        for (uint p = 0u; p < 4u && draw; p++) {
            vec4 pl = planes[p];
            vec3 v = mix(lo, hi, step(vec3(0.0), pl.xyz));
            draw = dot(pl.xyz, v) + pl.w >= 0.0;
        }
    }
    // Opaque: one command per face direction the camera can see (faces by Face::id).
    uint counts[6];
    for (uint i = 0u; i < 3u; i++) {
        uint w = draw ? sections[r + 11u + i] : 0u;
        counts[2u * i] = w & 0xFFFFu;
        counts[2u * i + 1u] = w >> 16;
    }
    bool facing[6] = bool[6](hi.y > 0.0, lo.y < 0.0, hi.z > 0.0, lo.z < 0.0, hi.x > 0.0, lo.x < 0.0);
    uint first = draw ? sections[r + 5u] : 0u;
    uint visible = 0u;
    for (uint f = 0u; f < 6u; f++) {
        if (!facing[f]) counts[f] = 0u;
        if (counts[f] != 0u) visible++;
    }
    if (misc.y != 0u) {
        uint at = visible == 0u ? 0u : atomicAdd(ctrl[0], visible);
        uint run = first;
        for (uint f = 0u; f < 6u; f++) {
            uint n = draw ? (sections[r + 11u + f / 2u] >> (16u * (f & 1u))) & 0xFFFFu : 0u;
            if (counts[f] != 0u) { write_cmd(at, counts[f], run); at++; }
            run += n;
        }
    } else {
        uint run = first;
        for (uint f = 0u; f < 6u; f++) {
            uint n = draw ? (sections[r + 11u + f / 2u] >> (16u * (f & 1u))) & 0xFFFFu : 0u;
            write_cmd(s * 6u + f, counts[f], run);
            run += n;
        }
    }
    // Translucent: sorted by distance bucket, far first (gpu_arena::translucent_sort_key).
    if (!draw || sections[r + 14u] == 0u) return;
    if (misc.z != 0u) {
        float d = length((lo + hi) * 0.5);
        uint bucket = BUCKETS - 1u - min(uint(d / 4.0), BUCKETS - 1u);
        uint i = atomicAdd(ctrl[2], 1u);
        items[i] = (bucket << 20) | s;
        atomicAdd(hist[bucket], 1u);
    } else {
        write_translucent(atomicAdd(ctrl[1], 2u), s);
    }
}
