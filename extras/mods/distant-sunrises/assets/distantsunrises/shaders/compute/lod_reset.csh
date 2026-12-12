#version 450
// Clears the counters, buckets and (uncounted) translucent commands.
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

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < BUCKETS) hist[i] = 0u;
    if (i < 16u) ctrl[i] = 0u;
    // Without a draw count every translucent slot is drawn: start them all empty.
    if (i < 2u * misc.x) write_cmd(misc.w + i, 0u, 0u);
}
