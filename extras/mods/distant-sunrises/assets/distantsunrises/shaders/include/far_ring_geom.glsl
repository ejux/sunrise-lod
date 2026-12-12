// Far ring geometry, shared by `ds_far_ring.vsh` (no shader pack) and the pack prelude of
// `far_ring_gpu.rs` (the pack's dh_terrain program). Needs the macros FAR_SAMPLES,
// FAR_SLOTS, FAR_ORIGIN, FAR_HOLE, FAR_BLEND and FAR_CAM (FarSamples, FarLevel, FarFrame) defined first:
// prefixed so the pack's own globals never clash.
//
// Each window sample (u, v) is a top of one spacing across whose corners take the average height
// and colour of the four cells around them (`far_corner`): one smooth surface. Walls towards the
// +u and +v neighbour are drawn only as skirts where that neighbour is hidden. Vertex id =
// cell * 12 + part * 4 + corner, with cell = v * 511 + u, part 0 top / 1 wall towards +u / 2 wall towards +v; slot = (origin_slot + (u, v)) % 511.
// Sample words: x = height (16 bits, (h + 128) * 8) | tag << 16 (low bytes of i, j);
// y = rgb | flags << 24 (1 valid, 2 water, 4 real LOD, 8 canopy).

const int FAR_SIDE = 511;

struct FarVertex {
    vec3 world;    // camera-relative
    vec3 normal;
    vec3 albedo;
    float face;    // per-face shade: top 1, +-z 0.8, +-x 0.6
    bool keep;     // false: missing sample, no wall here, or inside the finer level's hole
    bool water;
    bool canopy;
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
    return float(s.x & 0xFFFFu) / 8.0 - 128.0;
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

// Inside the LOD's reach the ring sinks a cell and a half, so the real LOD always wins there
// (a cell's one height sits above real valleys); it still shows where the LOD has not filled.
float far_sink(ivec2 uv) {
    vec2 centre = FAR_ORIGIN.xy + vec2(uv) * FAR_ORIGIN.z;
    // GPU-resident path (FAR_FINE.w): the ring is the LOD, nothing to sink under.
    if (FAR_FINE.w != 0) return 0.0;
    return length(centre) < FAR_CAM.z ? 1.5 * FAR_ORIGIN.z : 0.0;
}

vec3 far_rgb(uvec2 s) {
    return vec3(float(s.y & 0xFFu), float((s.y >> 8) & 0xFFu), float((s.y >> 16) & 0xFFu)) / 255.0;
}

struct FarCorner {
    float y;
    vec3 n;
    vec3 rgb;      // average colour of the usable cells of the same kind (water or land) as own
};

// Corner `dir` (+-1, +-1) of cell uv: the average height of the usable cells of the four around
// it, the slope across them and their colour. Every cell sharing the corner gets the same height
// (it depends only on those four), so the tops form one surface without cracks; cliffs become
// one-cell slopes (the fragment shader paints steep ones as rock).
FarCorner far_corner(ivec2 uv, ivec2 dir, uvec2 own, float own_h) {
    float hs[4];
    float sum = 0.0, kinds = 0.0;
    int n = 0;
    vec3 rgb = vec3(0.0);
    uint own_water = (own.y >> 24) & 2u;
    for (int k = 0; k < 4; k++) {
        ivec2 o = uv + ivec2(k & 1, k >> 1) * dir;
        bool inside = all(greaterThanEqual(o, ivec2(0))) && all(lessThan(o, ivec2(FAR_SIDE)));
        uvec2 t = k == 0 ? own : (inside ? far_fetch(o) : uvec2(0u));
        bool u = inside && far_usable(t, o);
        float h = u ? far_height(t) - far_sink(o) : own_h;
        hs[k] = h;
        if (u) {
            sum += h;
            n++;
            if (((t.y >> 24) & 2u) == own_water) {
                rgb += far_rgb(t);
                kinds += 1.0;
            }
        }
    }
    FarCorner c;
    c.y = n > 0 ? sum / float(n) : own_h;
    float dx = (hs[1] + hs[3] - hs[0] - hs[2]) * 0.5 * float(dir.x);
    float dz = (hs[2] + hs[3] - hs[0] - hs[1]) * 0.5 * float(dir.y);
    c.n = normalize(vec3(-dx, FAR_ORIGIN.z, -dz));
    c.rgb = kinds > 0.0 ? rgb / kinds : far_rgb(own);
    return c;
}

// Over vanilla's loaded square (FAR_BLEND.z blocks around the camera): real terrain draws there.
// Vanilla also skips sections farther above or below than its reach (camera high up): the ring
// stays there. FAR_BLEND.z < 0: vanilla's chunks are still loading; the ring stands in.
bool far_over_vanilla(ivec2 uv, float y) {
    vec2 centre = FAR_ORIGIN.xy + vec2(uv) * FAR_ORIGIN.z;
    return max(abs(centre.x), abs(centre.y)) < abs(FAR_BLEND.z)
        && abs(y - FAR_CAM.x) < abs(FAR_BLEND.z) - 16.0;
}

// Inside the finer level's hole, over finer tiles already written.
bool far_in_hole(ivec2 uv) {
    vec2 w = vec2(uv);
    return FAR_HOLE.x <= FAR_HOLE.z && all(greaterThan(w, FAR_HOLE.xy)) && all(lessThan(w, FAR_HOLE.zw))
        && far_finer_covers(uv);
}

FarVertex far_ring_vertex(int vi) {
    int cell = vi / 12;
    int part = (vi % 12) / 4;
    int corner = vi % 4;
    ivec2 uv = ivec2(cell % FAR_SIDE, cell / FAR_SIDE);
    ivec2 other = part == 1 ? uv + ivec2(1, 0) : (part == 2 ? uv + ivec2(0, 1) : uv);
    uvec2 s = far_fetch(uv);
    bool ok = far_usable(s, uv);
    float h = ok ? far_height(s) - far_sink(uv) : 0.0;
    float spacing = FAR_ORIGIN.z;
    uint flags = s.y >> 24;
    bool loading = FAR_BLEND.z < 0.0;
    bool hidden = far_in_hole(uv) || (!loading && far_over_vanilla(uv, h));

    // Corner position in cell units from the sample centre.
    vec2 c;
    float y = h;
    vec3 n = vec3(0.0, 1.0, 0.0);
    vec3 rgb = far_rgb(s);
    bool keep = ok && !hidden;
    if (part == 0) {
        c = vec2(float(corner & 1), float(corner >> 1)) - 0.5;
        if (keep) {
            FarCorner fc = far_corner(uv, ivec2(sign(c)), s, h);
            y = fc.y;
            n = fc.n;
            rgb = fc.rgb;
        }
    } else {
        float along = float(corner & 1) - 0.5;
        c = part == 1 ? vec2(0.5, along) : vec2(along, 0.5);
        // Walls only where the neighbour is not drawn by this level (the finer level's hole,
        // vanilla's square): a skirt from this cell's top edge to the neighbour's height, over
        // the seam between them. Everywhere else the tops already join.
        bool inside = all(lessThan(other, ivec2(FAR_SIDE)));
        uvec2 t = inside ? far_fetch(other) : s;
        float h2 = h;
        keep = keep && inside && far_usable(t, other);
        if (keep) {
            h2 = far_height(t) - far_sink(other);
            keep = abs(h2 - h) > 0.01 && (far_in_hole(other) || (!loading && far_over_vanilla(other, h2)));
        }
        if (keep) {
            FarCorner fc = far_corner(uv, ivec2(sign(c)), s, h);
            y = (corner >> 1) == 1 ? fc.y : h2;
            float side = fc.y > h2 ? 1.0 : -1.0;
            n = part == 1 ? vec3(side, 0.0, 0.0) : vec3(0.0, 0.0, side);
        }
    }
    // A hair outward so neighbouring tops overlap instead of leaving pinholes.
    c *= 1.0 + 0.004;

    vec2 xz = FAR_ORIGIN.xy + (vec2(uv) + c) * spacing;
    float drop = FAR_CAM.w * dot(xz, xz);
    // While vanilla loads, cells over its square stand in 4 blocks under where its chunks will be.
    float stand_in = loading && far_over_vanilla(uv, h) ? 4.0 : 0.0;

    FarVertex v;
    // About a block under the real LOD, so the LOD wins wherever both draw.
    v.world = vec3(xz.x, y - FAR_CAM.x - 1.0 - drop - stand_in, xz.y);
    v.normal = n;
    v.albedo = rgb;
    v.face = part == 0 ? 1.0 : (part == 1 ? 0.6 : 0.8);
    v.keep = keep;
    v.water = (flags & 2u) != 0u && part == 0;
    v.canopy = (flags & 8u) != 0u;
    return v;
}
