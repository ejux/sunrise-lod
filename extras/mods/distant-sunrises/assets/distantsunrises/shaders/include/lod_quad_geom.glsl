// Arena quad decoding shared by `core/lod_quad*.vsh` and the shader-pack prelude
// (`shader_pack::PACK_VERTEX_PRELUDE_BODY`), so it uses no #define and no #include. Expects the
// blocks of `render_bridge::quad_layout()` with instance names ds_q (QuadParams), ds_quads,
// ds_owners, ds_sections, ds_models and ds_tints.
// Records: `PackedQuad` (mesh.rs), `gpu_arena::section_record`, `pipeline::model_words`.

struct LodVertex {
    vec3 rel;        // camera-relative position (blocks)
    vec2 uv;         // position across the face in voxels (tiles repeat per voxel)
    uint model;
    uint face;
    uint biome;
    uint block_light;
    uint sky_light;
    uint level;
    bool water;
};

vec4 lod_unpack(uint c) {
    return vec4(c & 0xFFu, (c >> 8) & 0xFFu, (c >> 16) & 0xFFu, c >> 24) / 255.0;
}

vec3 lod_face_normal(uint face) {
    vec3 n = vec3(0.0);
    n[face == 4u || face == 5u ? 0 : (face < 2u ? 1 : 2)] = (face & 1u) == 1u ? 1.0 : -1.0;
    return n;
}

// Vanilla directional shading: up 1, down 0.5, north/south 0.8, east/west 0.6.
float lod_face_shade(uint face) {
    return face == 1u ? 1.0 : (face == 0u ? 0.5 : (face < 4u ? 0.8 : 0.6));
}

uint lod_model_word(uint model, uint word) {
    return ds_models.models[model * 21u + word];
}

// The face's colour without texture: its average, tinted (only its tinted share when partial).
vec4 lod_flat_colour(uint model, uint face, uint biome) {
    uint info = lod_model_word(model, face * 3u);
    vec4 avg = lod_unpack(lod_model_word(model, face * 3u + 1u));
    uint kind = (info >> 19) & 7u;
    if (kind == 0u) return avg;
    vec3 tint = kind == 4u ? lod_unpack(lod_model_word(model, 20u)).rgb
        : lod_unpack(ds_tints.tints[min(biome, 4095u) * 3u + kind - 1u]).rgb;
    if ((info & (1u << 18)) == 0u) return vec4(avg.rgb * tint, avg.a);
    vec4 t = lod_unpack(lod_model_word(model, face * 3u + 2u));
    return vec4(max(avg.rgb + t.a * t.rgb * (tint - 1.0), 0.0), avg.a);
}

LodVertex lod_vertex(uint vid) {
    uint quad = vid >> 2;
    uint corner = vid & 3u;
    uvec2 q = ds_quads.quads[quad];
    uint slot = ds_owners.owners[quad >> 6];
    uint r = slot * 15u;
    ivec3 spos = ivec3(ds_sections.sections[r], ds_sections.sections[r + 1u], ds_sections.sections[r + 2u]);
    uint level = ds_sections.sections[r + 3u] & 0xFFu;

    LodVertex v;
    v.face = (q.x >> 15) & 7u;
    v.model = q.y & 0xFFFFu;
    v.biome = (q.y >> 16) & 0xFFFu;
    v.block_light = q.y >> 28;
    v.sky_light = q.x >> 28;
    v.level = level;
    float w = float(((q.x >> 18) & 15u) + 1u);
    float h = float(((q.x >> 22) & 15u) + 1u);
    vec3 p = vec3(q.x & 31u, (q.x >> 5) & 31u, (q.x >> 10) & 31u);
    float cu = float(corner & 1u), cv = float(corner >> 1);
    // Tangents per axis as `mesh::tangent_extent`: X faces span (z: w, y: h), Y (x: w, z: h),
    // Z (x: w, y: h).
    uint axis = v.face >= 4u ? 0u : (v.face < 2u ? 1u : 2u);
    if ((v.face & 1u) == 1u) p[axis] += 1.0;
    if (axis == 0u) { p.z += cu * w; p.y += cv * h; }
    else if (axis == 1u) { p.x += cu * w; p.z += cv * h; }
    else { p.x += cu * w; p.y += cv * h; }
    v.uv = vec2(cu * w, cv * h);

    float scale = float(1u << level);
    ivec3 base = spos * int(32u << level) - ds_q.cam_base.xyz * 32;
    vec3 local = p * scale;
    v.water = (lod_model_word(v.model, 18u) & 8u) != 0u && v.face == 1u;
    if (v.water) {
        // Vanilla water stands 8/9 of a block; coarse sea-level water (its voxel top at 64)
        // drops one more block onto detail-0 water.
        float top = float(spos.y * int(32u << level)) + local.y;
        local.y -= 1.0 / 9.0;
        if (level >= 1u && top == 64.0) local.y -= 1.0;
    }
    v.rel = vec3(base) + local - ds_q.cam_sub.xyz;
    return v;
}
