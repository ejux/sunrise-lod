// Far ring geometry, shared by `ds_far_ring.vsh` (no shader pack) and the pack prelude of
// `far_ring_gpu.rs` (the pack's dh_terrain program). Needs the macros FAR_SAMPLES,
// FAR_SLOTS, FAR_ORIGIN, FAR_HOLE, FAR_BLEND and FAR_CAM (FarSamples, FarLevel, FarFrame) defined first:
// prefixed so the pack's own globals never clash.
//
// Cells, not a smooth surface: each window sample (u, v) is a flat box top of one spacing across,
// plus a wall to its +u and +v neighbour. Vertex id = cell * 12 + part * 4 + corner, with cell =
// v * 511 + u, part 0 top / 1 wall towards +u / 2 wall towards +v; slot = (origin_slot + (u, v)) % 511.
// Sample words: x = height (16 bits, (h + 128) * 8) | tag << 16 (low bytes of i, j);
// y = rgb | flags << 24 (1 valid, 2 water, 4 real LOD, 8 canopy). A water cell's height is its sea
// floor's: FAR_SEABED true draws that floor (the surface is a separate translucent pass,
// ds_far_water); false (shader packs) draws flat water at sea level instead.

const int FAR_SIDE = 511;

struct FarVertex {
    vec3 world;    // camera-relative
    vec3 normal;
    vec3 albedo;
    float face;    // per-face shade: top 1, +-z 0.8, +-x 0.6
    bool keep;     // false: missing sample, no wall here, or inside the finer level's hole
    bool cull;     // !keep for a reason shared by the quad's four corners (safe to collapse)
    bool water;
    bool canopy;
    vec2 tex;      // block-space face coordinates (one texture tile per block)
    float height;  // the cell's top (its sea floor for water), blocks
    float block_y; // this vertex's block height (before the sink, offset and curvature)
    uint kind;     // surface kind (sample bits 28..31; far_ring_gpu::TEXTURE)
};

uvec2 far_fetch(ivec2 uv) {
    ivec2 slot = (FAR_SLOTS.xy + uv) % FAR_SIDE;
    return FAR_SAMPLES[slot.y * FAR_SIDE + slot.x];
}

bool far_usable(uvec2 s, ivec2 uv) {
    uint tag = s.x >> 16;
    uint want = (uint(FAR_SLOTS.z + uv.x) & 255u) | ((uint(FAR_SLOTS.w + uv.y) & 255u) << 8);
    return ((s.y >> 24) & 1u) != 0u && tag == want;
}

float far_height(uvec2 s) {
    // Whole blocks, as Minecraft terrain steps.
    return floor(float(s.x & 0xFFFFu) / 8.0 - 128.0 + 0.5);
}

const float FAR_SEA_TOP = 63.0;

// The top drawn for sample s: flat sea level for water without the seabed pass.
float far_top(uvec2 s) {
    return (!FAR_SEABED && ((s.y >> 24) & 2u) != 0u) ? FAR_SEA_TOP : far_height(s);
}

// Whether the finer level has written the tile holding finer sample m (world, mod 1024).
// (FAR_FINE, FAR_TILES: FarLevel's fine and finer_tiles.)
bool far_finer_tile(ivec2 m) {
    int bit = (m.x >> 5) + 32 * (m.y >> 5);
    return ((FAR_TILES[bit >> 7][(bit >> 5) & 3] >> uint(bit & 31)) & 1u) != 0u;
}

// Whether the finer level covers cell uv: its sample 2i and both half-covered neighbours are written.
bool far_finer_covers(ivec2 uv) {
    if (FAR_FINE.z == 0) return true;
    ivec2 m = ((FAR_FINE.xy + uv) & 511) * 2;
    ivec2 lo = (m + 1023) & 1023, hi = (m + 1) & 1023;
    return far_finer_tile(lo) && far_finer_tile(ivec2(hi.x, lo.y))
        && far_finer_tile(ivec2(lo.x, hi.y)) && far_finer_tile(hi);
}

// Whether vanilla draws the chunk under camera-relative `rel` (the bitmap covers 40 chunks
// around the camera's; past it, as before the bitmap, the square alone decides).
bool far_vanilla_drawn(vec2 rel) {
    ivec2 c = ivec2(floor((FAR_CAMXZ.xy + rel) / 16.0));
    // Past the bitmap: vanilla's view distance circle (`isInViewDistance`, a column of slack
    // an axis), not its square (the corners showed sky at rd > 40).
    if (abs(c.x) > 40 || abs(c.y) > 40) {
        float rd = floor(abs(FAR_BLEND.z) / 16.0 + 0.5);
        vec2 g = max(abs(vec2(c)) - 1.0, 0.0);
        return dot(g, g) < rd * rd;
    }
    uint i = uint((c.y + 40) * 81 + (c.x + 40));
    return (FAR_VDRAWN[i >> 7u][(i >> 5u) & 3u] & (1u << (i & 31u))) != 0u;
}

// Whether vanilla draws all of the xz box lo..hi (camera-relative): its four corners' chunks.
bool far_vanilla_covers(vec2 lo, vec2 hi) {
    return far_vanilla_drawn(lo) && far_vanilla_drawn(hi)
        && far_vanilla_drawn(vec2(lo.x, hi.y)) && far_vanilla_drawn(vec2(hi.x, lo.y));
}

// Real LOD under the ring (octree path): the ring sits a block lower so the LOD wins. The
// GPU-resident ring is the LOD, so it sits at the real height (a block low showed sky through
// the seam at vanilla's border).
float far_under() { return FAR_FINE.w != 0 ? 0.0 : 1.0; }

// Cells of 1-8 blocks cover their sample's blocks [i*s, i*s + s), so they tile chunks; coarser
// cells stay centred on their sample (the far terrain averages sub-samples around it).
float far_align() { return FAR_ORIGIN.z <= 8.0 ? 0.5 : 0.0; }

// Inside the LOD's reach the ring sinks a cell and a half, so the real LOD always wins there
// (a cell's one height sits above real valleys); it still shows where the LOD has not filled.
float far_sink(ivec2 uv) {
    vec2 centre = FAR_ORIGIN.xy + vec2(uv) * FAR_ORIGIN.z;
    // GPU-resident path (FAR_FINE.w): the ring is the LOD, nothing to sink under.
    if (FAR_FINE.w != 0) return 0.0;
    return length(centre) < FAR_CAM.z ? 1.5 * FAR_ORIGIN.z : 0.0;
}

// Box mode (FAR_FINE.w == 2, `tree_lod`): FAR_SAMPLES holds boxes, two words pairs each:
// x = x | z << 16 (int16, blocks from the anchor at FAR_ORIGIN.xy), y = (y0 + 1024) | height << 16;
// then rgb | kind << 24, and the box's width (1, 2 or 4 blocks). Vertex id = box * 36 + face * 6
// + corner of its two triangles; faces top, bottom, +x, -x, +z, -z. Hidden inside vanilla's
// square.
FarVertex far_box_vertex(int vi) {
    int b = vi / 36;
    int face = (vi % 36) / 6;
    const int CORNER[6] = int[6](0, 1, 2, 2, 1, 3);
    int corner = CORNER[vi % 6];
    uvec2 p = FAR_SAMPLES[b * 2];
    uvec2 q = FAR_SAMPLES[b * 2 + 1];
    vec2 at = vec2(float(int(p.x << 16) >> 16), float(int(p.x) >> 16));
    float y0 = float(p.y & 0xFFFFu) - 1024.0;
    float tall = float(p.y >> 16);
    float s = float(q.y & 0xFFu);
    vec2 uv = vec2(float(corner & 1), float(corner >> 1));
    vec3 l;
    vec3 n;
    float shade;
    if (face == 0) { l = vec3(uv.x, 1.0, uv.y); n = vec3(0.0, 1.0, 0.0); shade = 1.0; }
    else if (face == 1) { l = vec3(uv.x, 0.0, uv.y); n = vec3(0.0, -1.0, 0.0); shade = 0.5; }
    else if (face == 2) { l = vec3(1.0, uv.y, uv.x); n = vec3(1.0, 0.0, 0.0); shade = 0.6; }
    else if (face == 3) { l = vec3(0.0, uv.y, uv.x); n = vec3(-1.0, 0.0, 0.0); shade = 0.6; }
    else if (face == 4) { l = vec3(uv.x, uv.y, 1.0); n = vec3(0.0, 0.0, 1.0); shade = 0.8; }
    else { l = vec3(uv.x, uv.y, 0.0); n = vec3(0.0, 0.0, -1.0); shade = 0.8; }
    vec2 xz = FAR_ORIGIN.xy + at + l.xz * s;
    float y = y0 + l.y * tall;
    vec2 lo = FAR_ORIGIN.xy + at, hi = lo + s - 0.001;
    // Never inside vanilla's square, drawn there yet or not: vanilla grows its own trees there,
    // on its real ground (the stand-in ground is a few blocks off, so these looked sunk into
    // it or stood in rivers), and the ring stands in under it while it loads.
    bool over_vanilla = max(max(abs(lo.x), abs(hi.x)), max(abs(lo.y), abs(hi.y))) < abs(FAR_BLEND.z);
    FarVertex v;
    float drop = FAR_CAM.w * dot(xz, xz);
    // A block under its height, as the ring's cells are drawn (the trees stand on them).
    v.world = vec3(xz.x, y - FAR_CAM.x - far_under() - drop, xz.y);
    v.normal = n;
    v.albedo = vec3(float(q.x & 0xFFu), float((q.x >> 8) & 0xFFu), float((q.x >> 16) & 0xFFu)) / 255.0;
    v.face = shade;
    // A face turned away from the camera (the same for its six vertices: they share its
    // plane) collapses: half of every box, and all bottoms seen from above.
    bool away = dot(n, v.world) > 0.0;
    v.keep = !over_vanilla && !away;
    v.cull = over_vanilla || away;
    v.water = false;
    v.kind = (q.x >> 24) & 15u;
    v.canopy = v.kind == 8u;
    v.tex = face < 2 ? l.xz * s : vec2((face < 4 ? l.z : l.x) * s, y);
    v.height = y0 + tall;
    v.block_y = y;
    return v;
}

bool far_in_hole(ivec2 uv) {
    vec2 w = vec2(uv);
    return FAR_HOLE.x <= FAR_HOLE.z && all(greaterThan(w, FAR_HOLE.xy)) && all(lessThan(w, FAR_HOLE.zw))
        && far_finer_covers(uv);
}

// Camera-relative low corner of cell uv's footprint.
vec2 far_cell_lo(ivec2 uv) {
    return FAR_ORIGIN.xy + (vec2(uv) + far_align() - 0.5) * FAR_ORIGIN.z;
}

// Never over vanilla's loaded square (FAR_BLEND.z blocks around the camera): real terrain. The
// cell's whole footprint decides: a cell sticking out past vanilla's edge stays, so no slit of
// sky opens between them. Vanilla also skips sections farther above or below than its reach
// (camera high up): the ring stays there.
bool far_over_vanilla(vec2 lo, vec2 hi, float y) {
    return max(max(abs(lo.x), abs(hi.x)), max(abs(lo.y), abs(hi.y))) < abs(FAR_BLEND.z)
        && abs(y - FAR_CAM.x) < abs(FAR_BLEND.z) - 16.0;
}

FarVertex far_ring_vertex(int vi) {
    if (FAR_FINE.w == 2) return far_box_vertex(vi);
    int cell = vi / 12;
    int part = (vi % 12) / 4;
    int corner = vi % 4;
    ivec2 uv = ivec2(cell % FAR_SIDE, cell / FAR_SIDE);
    ivec2 other = part == 1 ? uv + ivec2(1, 0) : (part == 2 ? uv + ivec2(0, 1) : uv);
    uvec2 s = far_fetch(uv);
    bool ok = far_usable(s, uv);
    float h = ok ? far_top(s) - far_sink(uv) : 0.0;
    float spacing = FAR_ORIGIN.z;
    uint flags = s.y >> 24;

    float h2 = h;
    bool both = ok;
    if (part != 0) {
        bool inside = all(lessThan(other, ivec2(FAR_SIDE)));
        uvec2 t = inside ? far_fetch(other) : s;
        both = ok && inside && far_usable(t, other);
        h2 = both ? far_top(t) - far_sink(other) : h;
        // Every step gets its wall: without one, sky shows through the gap at grazing angles.
        if (abs(h2 - h) < 0.01) both = false;
    }

    // Corner position in cell units from the sample centre.
    vec2 c;
    float y;
    vec3 n = vec3(0.0, 1.0, 0.0);
    // The wall belongs to the higher cell's colour; the lower one shows through it.
    uvec2 colour_from = s;
    vec2 tex;
    if (part == 0) {
        c = vec2(float(corner & 1), float(corner >> 1)) - 0.5;
        y = h;
        tex = (c + 0.5) * spacing;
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
        if (h2 > h && both) colour_from = far_fetch(other);
        tex = vec2((along + 0.5) * spacing, y);
    }
    // A hair outward so neighbouring boxes overlap instead of leaving pinholes.
    c *= 1.0 + 0.004;

    float align = far_align();
    vec2 xz = FAR_ORIGIN.xy + (vec2(uv) + c + align) * spacing;
    float drop = FAR_CAM.w * dot(xz, xz);
    vec2 w = vec2(uv);
    vec2 lo = far_cell_lo(uv), hi = lo + spacing - 0.001;
    bool vanilla_drawn = far_vanilla_covers(lo, hi);
    bool over_vanilla = far_over_vanilla(lo, hi, y);
    // FAR_BLEND.z < 0 (vanilla's chunks are still loading) or a chunk vanilla does not draw
    // yet: stand in, 4 blocks under them (no void until vanilla's mesh is up).
    float stand_in = 0.0;
    if (over_vanilla && (FAR_BLEND.z < 0.0 || !vanilla_drawn)) {
        over_vanilla = false;
        stand_in = 4.0;
    }
    // A wall at vanilla's edge stays while the cell past it draws: vanilla culls its border
    // faces, so without it the step showed sky (the +x and +z edges, where walls belong to the
    // cell inside).
    if (part != 0 && over_vanilla) {
        vec2 olo = far_cell_lo(other);
        bool other_over = far_over_vanilla(olo, olo + spacing - 0.001, y)
            && FAR_BLEND.z > 0.0 && far_vanilla_covers(olo, olo + spacing - 0.001);
        over_vanilla = other_over;
    }
    bool in_hole = far_in_hole(uv);
    // Likewise at the finer level's edge: its last cells have no wall outwards, so the wall from
    // a hole cell stays while the cell past the hole draws (sky showed along the +x, +z edges).
    if (part != 0 && in_hole) in_hole = far_in_hole(other);

    FarVertex v;
    // At the real height (GPU path), or a block under the real LOD so it wins (octree path).
    v.world = vec3(xz.x, y - FAR_CAM.x - far_under() - drop - stand_in, xz.y);
    v.normal = n;
    v.albedo = vec3(float(colour_from.y & 0xFFu), float((colour_from.y >> 8) & 0xFFu),
        float((colour_from.y >> 16) & 0xFFu)) / 255.0;
    v.face = part == 0 ? 1.0 : (part == 1 ? 0.6 : 0.8);
    v.water = (flags & 2u) != 0u && part == 0;
    // Over the loaded square (any part of the cell) the real chunks' water and sea floor draw: a
    // ring water top at sea level would hide that floor and double the water. It sinks below any
    // sea floor instead, keeping its baked colour: the floor covers it, and it still fills a chunk
    // whose floor is not drawn yet (or past the square, where the LOD's water stops).
    // (Flat water only: a sea floor already sits under the real one.)
    if (!FAR_SEABED && v.water && FAR_BLEND.z > 0.0
        && max(max(max(lo.x, -hi.x), max(lo.y, -hi.y)), 0.0) < FAR_BLEND.z && vanilla_drawn)
        v.world.y -= 128.0;
    v.keep = (part == 0 ? ok : both) && !in_hole && !over_vanilla;
    // A wall's over_vanilla depends on the corner's height; everything else is per cell or wall.
    v.cull = !(part == 0 ? ok : both) || in_hole || (part == 0 && over_vanilla);
    v.canopy = ((colour_from.y >> 24) & 8u) != 0u;
    v.tex = tex;
    v.height = h;
    // Shaded at its own height: a sunk cell (where the LOD has not filled yet) is still dry land,
    // not a sea floor 48-192 blocks down (it showed black).
    v.block_y = y + far_sink(uv);
    v.kind = (colour_from.y >> 28) & 15u;
    return v;
}
