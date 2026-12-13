// Fragment stage of the arena quad pipelines (`core/lod_quad*.fsh`); DS_TRANSLUCENT_PASS set
// for the translucent pipeline.
#include <distantsunrises:lod_quad_blocks.glsl>
#include <distantsunrises:lod_quad_geom.glsl>
#include <distantsunrises:far_fog.glsl>

layout(location = 0) in vec3 rel_pos;
layout(location = 1) in vec2 uv;
layout(location = 2) flat in uvec4 ids;
layout(location = 3) flat in vec3 light;
layout(location = 4) flat in uint sky;

layout(location = 0) out vec4 out_color;

const float BAYER4[16] = float[16](
    0.0, 8.0, 2.0, 10.0,
    12.0, 4.0, 14.0, 6.0,
    3.0, 11.0, 1.0, 9.0,
    15.0, 7.0, 13.0, 5.0);

bool ds_vanilla_drawn(ivec2 c) {
    // Past the bitmap: as before the bitmap, assume drawn.
    if (abs(c.x) > 40 || abs(c.y) > 40) return true;
    uint i = uint((c.y + 40) * 81 + (c.x + 40));
    return (ds_q.vdrawn[i >> 7u][(i >> 5u) & 3u] & (1u << (i & 31u))) != 0u;
}

void main() {
    uint model = ids.x, face = ids.y, biome = ids.z;
    // Derivatives before any discard: the dither below kills single pixels of a quad, after
    // which dFdx/dFdy are undefined (texture/flat-colour flicker along the fade band).
    vec2 t = uv * 8.0;
    float texels_per_px = max(length(dFdx(t)), length(dFdy(t)));
    float d = length(rel_pos);
    float clip_dist = ds_q.fog_clip.z;

    // Never over chunks vanilla draws (translucent: from one chunk further in).
    vec2 c = floor((ds_q.cam_sub.xz + rel_pos.xz) / 16.0) - floor(ds_q.cam_sub.xz / 16.0);
    bool vanilla_here = ds_vanilla_drawn(ivec2(c));
    float mask = ds_q.misc.y;
#ifdef DS_TRANSLUCENT_PASS
    // Water starts a chunk inside the floor's cut: over vanilla's outermost drawn ring its water
    // did not always cover the LOD floor past it, leaving bare sea floor along the seam.
    if (mask > 1.0) mask -= 1.0;
#endif
    if (mask > 0.0) {
        // Vanilla also skips sections farther above or below than its reach (as the far ring
        // assumes): high above, the LOD stays.
        // Only over chunks vanilla really draws: elsewhere (an unmeshed edge chunk, a chunk
        // still loading) the LOD stays, sea floor and water together.
        if (dot(c, c) < mask * mask && abs(rel_pos.y) < mask * 16.0 - 16.0
            && vanilla_here) discard;
    }
    // Fade in past vanilla's terrain with an ordered dither.
    if (clip_dist > 0.0 && d < 1.5 * clip_dist && vanilla_here) {
        if (d < clip_dist) discard;
        float coverage = smoothstep(clip_dist, 1.5 * clip_dist, d);
        ivec2 px = ivec2(gl_FragCoord.xy) & 3;
        if (coverage <= (BAYER4[px.y * 4 + px.x] + 0.5) / 16.0) discard;
    }
    bool far_ring = ds_q.fog_clip.w < 0.0;
    if (far_ring && length(rel_pos.xz) > -ds_q.fog_clip.w) discard;

    uint info = lod_model_word(model, face * 3u);
    uint flags = lod_model_word(model, 18u);
    vec4 flat_col = lod_flat_colour(model, face, biome);
    vec4 col = flat_col;
    uint tile = info & 0xFFFFu;
    if (tile != 0xFFFFu) {
        // The 8x8 tile repeats per voxel; far away it blends into the flat colour so distant
        // faces do not shimmer (a two-level software mip).
        float far_mix = smoothstep(1.0, 3.0, texels_per_px);
        ivec2 txy = ivec2(fract(uv) * 8.0) & 7;
        ivec2 at = ivec2(int(tile & 127u) * 8, int(tile >> 7) * 8) + txy;
        vec4 texel = texelFetch(BlockAtlas, at, 0);
        uint kind = (info >> 19) & 7u;
        if (kind != 0u) {
            bool partial = (info & (1u << 18)) != 0u;
            bool tinted_texel = !partial || abs(texel.a - 254.0 / 255.0) < 0.5 / 255.0;
            if (partial && tinted_texel) texel.a = 1.0;
            if (tinted_texel) {
                vec3 tint = kind == 4u ? lod_unpack(lod_model_word(model, 20u)).rgb
                    : lod_unpack(ds_tints.tints[min(biome, 4095u) * 3u + kind - 1u]).rgb;
                texel.rgb *= tint;
            }
        }
        col = mix(texel, flat_col, far_mix);
    }
#ifdef DS_TRANSLUCENT_PASS
    if (col.a < 1.0 / 255.0) discard;
    // Past vanilla's square the GPU far ring's water (vanilla's look, baked) lies above this
    // sea floor: water drawn over it would be doubled, so the ring's shows alone.
    if (ds_q.misc.w != 0.0 && (lod_model_word(model, 18u) & 8u) != 0u && face == 1u
        && max(abs(rel_pos.x), abs(rel_pos.z)) >= ds_q.misc.w) discard;
#else
    if ((info & (1u << 17)) != 0u && col.a < 0.5) discard;
    col.a = 1.0;
#endif
    float shade = ds_q.misc.x != 0.0 && (flags & 4u) != 0u ? lod_face_shade(face) : 1.0;
    vec3 rgb = col.rgb * shade * light;
#ifndef DS_TRANSLUCENT_PASS
    // Under the sea, sky light falls by one level per block of water, as in vanilla: a deep floor
    // goes dark under the translucent surface (no bright patches where its material changes).
    // shortcut: depth from sea level 63 (overworld). Faces under open sky (full sky light) are dry
    // land below 63 (valleys, badlands floors), not sea floor: no darkening there.
    float depth = 63.0 - (rel_pos.y + ds_q.misc.z);
    if (depth > 0.0 && sky < 15u) {
        float sky_left = clamp(15.0 - depth, 0.0, 15.0);
        vec3 dim = textureLod(Lightmap, vec2(0.5, sky_left + 0.5) / 16.0, 0.0).rgb;
        rgb = min(rgb, col.rgb * shade * dim);
    }
#endif

    if (far_ring) {
        rgb = apply_far_fog(rgb, rel_pos, ds_q.misc.z, ds_q.fog_clip.x, ds_q.fog_clip.y,
            ds_q.fog_color.rgb, vec3(0.0, 1.0, 0.0), 0.0, ds_q.far.x);
    } else {
        float fd = ds_q.fog_clip.w != 0.0 ? d : max(length(rel_pos.xz), abs(rel_pos.y));
        float f = clamp((fd - ds_q.fog_clip.x) / max(ds_q.fog_clip.y - ds_q.fog_clip.x, 1.0), 0.0, 1.0);
        rgb = mix(rgb, ds_q.fog_color.rgb, f * (2.0 - f));
    }
    out_color = vec4(max(rgb, vec3(0.0)), col.a);
}
