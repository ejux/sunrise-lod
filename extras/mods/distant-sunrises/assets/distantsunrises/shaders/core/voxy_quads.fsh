#version 450
#ifdef TRANSLUCENT
#include <minecraft:oit.glsl>
#endif

// Baked-texture shading for GPU-pulled quads (behaviour: Voxy lod/gl46/quads.frag).
// Lighting and fog are applied in the same gamma space as vanilla terrain.
// Define TRANSLUCENT for the translucent pass (alpha kept, only alpha == 0 discarded);
// the opaque pass forces alpha = 1 and discards cutout texels with alpha <= 0.1 (Voxy).

layout(std140) uniform QuadParams {
    mat4 view_proj;
    ivec3 base_section;
    int shading_enabled;
    vec3 camera_sub_pos;
    float near_plane;
    // x/y: fog start/end, or with the far ring on (w < 0) height-fog density/falloff;
    // z: near clip; w: spherical fog (0/1), or minus the LOD's reach with the far ring on.
    vec4 fog_and_clip;
    vec3 fog_color;
    float vanilla_mask_chunks;
};

layout(std430) readonly buffer ModelBuffer { uint models[]; };
uniform sampler2D BlockAtlas;

layout(location = 0) in flat uvec4 inter;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec3 rel_pos;
layout(location = 4) in flat vec3 lit_shade;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 out_color;
#endif

#include <distantsunrises:far_fog.glsl>

vec4 unpack_rgba(uint c) {
    return vec4(float(c & 0xFFu), float((c >> 8) & 0xFFu), float((c >> 16) & 0xFFu), float(c >> 24)) / 255.0;
}

void main() {
    // Hoist screen-space derivatives to uniform control flow before any discard/branch.
    vec2 duv_x = dFdx(uv);
    vec2 duv_y = dFdy(uv);

    uint face = inter.x & 0xFFu;
    uint model_id = inter.x >> 8;
    uint mbase = model_id * 16u;
    uint mflags = models[mbase + 12u];
    bool translucent = (mflags & 1u) != 0u;
    bool cutout = (mflags & 4u) != 0u;
    uint tint_kind = (mflags >> 4) & 15u;

    // Never draw over loaded vanilla chunks (Voxy masks per chunk): the disc of chunks around
    // the camera's chunk that vanilla renders, less a one-chunk margin.
    if (vanilla_mask_chunks > 0.0) {
        // base_section * 32 is a whole number of chunks, so the delta only needs the camera's
        // offset within its section: small floats, exact at any world coordinate.
        vec2 chunk_delta = floor((camera_sub_pos.xz + rel_pos.xz) / 16.0)
            - floor(camera_sub_pos.xz / 16.0);
        // Only where vanilla can still show its terrain: past its render distance in 3D (looking
        // down from high up) vanilla is fogged out, and masking there left holes to the sky.
        float vanilla_reach = (vanilla_mask_chunks + 1.0) * 16.0;
        // Translucent LOD (water) hides over the whole loaded disc, margin chunk included: over
        // vanilla's own last ring both water layers blend, a darker seam band.
        float mask = translucent ? vanilla_mask_chunks + 1.0 : vanilla_mask_chunks;
        if (dot(chunk_delta, chunk_delta) < mask * mask
            && dot(rel_pos, rel_pos) < vanilla_reach * vanilla_reach) {
            discard;
        }
    }

    // Distant Horizons near-clip dither (`terrain/gl/frag.frag:147-166`,
    // `GlDhTerrainShaderProgram.java:267,321`): smooth Bayer 4x4 fade across
    // `[clip_dist, clip_dist * 1.5]` where `clip_dist = RenderUtil.getNearClipPlaneInBlocks()`.
    float clip_dist = fog_and_clip.z;
    if (clip_dist > 0.0) {
        float view_dist = length(rel_pos);
        if (view_dist < clip_dist * 1.5) {
            const float BAYER_4X4[16] = float[16](
                0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
               12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
                3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
               15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
            );
            ivec2 bayer_xy = ivec2(gl_FragCoord.xy) & 3;
            float world_noise = BAYER_4X4[(bayer_xy.y << 2) | bayer_xy.x] + 0.001;
            float fade_step = smoothstep(clip_dist, clip_dist * 1.5, view_dist);
            if (fade_step <= world_noise) {
                discard;
            }
        }
    }

    // Far ring on: dither out over the last 12% of the LOD's reach, where the far ring dithers in.
    bool far_ring = fog_and_clip.w < 0.0;
    if (far_ring) {
        float reach = -fog_and_clip.w;
        float fade_out = smoothstep(reach * 0.88, reach, length(rel_pos.xz));
        if (fade_out > 0.0) {
            const float BAYER[16] = float[16](
                0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
               12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
                3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
               15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
            );
            ivec2 b = ivec2(gl_FragCoord.xy) & 3;
            if (fade_out > BAYER[(b.y << 2) | b.x] + 0.001) discard;
        }
    }

    uint tile_origin = models[mbase + face];
    uint tile_size_packed = models[mbase + 14u];
    vec2 tile_px = vec2(float(tile_size_packed & 0xFFFFu), float(tile_size_packed >> 16));
    uint face_tint_state = (mflags >> (16u + face * 2u)) & 3u;
    vec3 tint = vec3(1.0);
    bool has_tint = inter.y != 0xFFFFFFFFu && inter.y != 0u;
    if (has_tint) {
        tint = vec3(float(inter.y & 0xFFu), float((inter.y >> 8) & 0xFFu), float((inter.y >> 16) & 0xFFu)) / 255.0;
    }

    vec4 avg_albedo = unpack_rgba(models[mbase + 6u + face]);
    vec4 albedo;
    float tex_alpha;
    if (tile_px.x > 0.0) {
        vec2 atlas_px = vec2(textureSize(BlockAtlas, 0));
        vec2 tile = floor(uv);
        vec2 f = uv - tile; // repeat inside the tile across merged quads
        vec2 origin = vec2(float(tile_origin & 0xFFFFu), float(tile_origin >> 16));
        vec2 inset = vec2(0.5) / tile_px; // keep bilinear taps inside the tile
        vec2 p = (origin + clamp(f, inset, vec2(1.0) - inset) * tile_px) / atlas_px;
        vec4 c0 = textureLod(BlockAtlas, p, 0.0);
        tex_alpha = c0.a;

        // 3-level software mip chain (4x4 -> 2x2 -> 1x1 avg) driven by screen-space UV footprint.
        // For partial-tint faces (e.g. grass_block_side: greyscale grass fringe on top row + brown
        // dirt below), test greyscale on the UNBLENDED nearest texel (`texelFetch`) so bilinear
        // filtering between grass and dirt never strips the green grass lip, and tint greyscale
        // texels BEFORE averaging for mip 1 / mip 2.
        float foot = max(length(duv_x), length(duv_y));
        float lod = clamp(log2(max(foot * tile_px.x, 1.0)), 0.0, 2.0);

        ivec2 iorigin = ivec2(origin);
        ivec2 itile = ivec2(tile_px);
        if (has_tint) {
            if (tint_kind == 4u || face_tint_state == 2u) {
                c0.rgb *= tint;
                avg_albedo.rgb *= tint;
            } else if (face_tint_state == 1u) {
                ivec2 nearest_px = iorigin + clamp(ivec2(floor(f * tile_px)), ivec2(0), itile - ivec2(1));
                vec4 raw0 = texelFetch(BlockAtlas, nearest_px, 0);
                if (abs(raw0.r - raw0.g) < 0.06 && abs(raw0.g - raw0.b) < 0.06) {
                    c0.rgb = raw0.rgb * tint;
                }
            }
        }

        if (lod <= 0.01) {
            albedo = c0;
        } else if (has_tint && face_tint_state == 1u) {
            // Partial-tint mip 1/2: sample unblended texels across the 4x4 tile, tint each
            // greyscale grass-fringe texel first, then average so distant slopes keep their green
            // grass lip instead of turning solid brown dirt.
            vec4 acc = vec4(0.0);
            vec4 q0 = texelFetch(BlockAtlas, iorigin + ivec2(0, 0), 0);
            vec4 q1 = texelFetch(BlockAtlas, iorigin + ivec2(itile.x - 1, 0), 0);
            vec4 q2 = texelFetch(BlockAtlas, iorigin + ivec2(0, itile.y - 1), 0);
            vec4 q3 = texelFetch(BlockAtlas, iorigin + ivec2(itile.x - 1, itile.y - 1), 0);
            if (abs(q0.r - q0.g) < 0.06 && abs(q0.g - q0.b) < 0.06) q0.rgb *= tint;
            if (abs(q1.r - q1.g) < 0.06 && abs(q1.g - q1.b) < 0.06) q1.rgb *= tint;
            if (abs(q2.r - q2.g) < 0.06 && abs(q2.g - q2.b) < 0.06) q2.rgb *= tint;
            if (abs(q3.r - q3.g) < 0.06 && abs(q3.g - q3.b) < 0.06) q3.rgb *= tint;
            acc = 0.25 * (q0 + q1 + q2 + q3);
            albedo = mix(c0, acc, clamp(lod * 0.5, 0.0, 1.0));
        } else {
            // Exact 2x2 mip (mip 1) from the four quadrant centers of the 4x4 tile.
            vec2 q00 = (origin + vec2(0.25, 0.25) * tile_px) / atlas_px;
            vec2 q10 = (origin + vec2(0.75, 0.25) * tile_px) / atlas_px;
            vec2 q01 = (origin + vec2(0.25, 0.75) * tile_px) / atlas_px;
            vec2 q11 = (origin + vec2(0.75, 0.75) * tile_px) / atlas_px;
            vec4 s00 = textureLod(BlockAtlas, q00, 0.0);
            vec4 s10 = textureLod(BlockAtlas, q10, 0.0);
            vec4 s01 = textureLod(BlockAtlas, q01, 0.0);
            vec4 s11 = textureLod(BlockAtlas, q11, 0.0);
            if (has_tint && (tint_kind == 4u || face_tint_state == 2u)) {
                s00.rgb *= tint; s10.rgb *= tint; s01.rgb *= tint; s11.rgb *= tint;
            }
            vec4 c1 = 0.25 * (s00 + s10 + s01 + s11);
            if (lod <= 1.0) {
                albedo = mix(c0, c1, lod);
            } else {
                albedo = mix(c1, avg_albedo, lod - 1.0);
            }
        }
    } else {
        albedo = avg_albedo;
        tex_alpha = albedo.a;
        if (has_tint && (tint_kind == 4u || face_tint_state == 2u)) {
            albedo.rgb *= tint;
        }
    }

#ifdef TRANSLUCENT
    if (tex_alpha == 0.0) discard;
#else
    if (cutout && tex_alpha <= 0.1) discard;
    albedo.a = 1.0;
#endif

#ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(gl_FragCoord.z, albedo.a);
    return;
#else
    vec3 rgb = albedo.rgb * lit_shade;

    // Atmospheric aerial-perspective haze + smooth far-horizon fade (Voxy
    // `blit_texture_depth_cutout.frag`: keeps foreground/midground crisp, adds soft pale-blue
    // haze across distant peaks and ridges, then blends smoothly into sky over the last 15%).
    if (far_ring) {
        float cam_y = float(base_section.y * 32) + camera_sub_pos.y;
        rgb = apply_far_fog(rgb, rel_pos, cam_y, fog_and_clip.x, fog_and_clip.y, fog_color,
            vec3(0.0, 1.0, 0.0), 0.0);
        vec4 far_color = vec4(max(rgb, vec3(0.0)), albedo.a);
#ifdef OIT_ACCUMULATE
        far_color = sampleColorForAccumulation(far_color);
#endif
        out_color = far_color;
        return;
    }
    float d = fog_and_clip.w != 0.0 ? length(rel_pos) : length(rel_pos.xz);
    float aerial_start = min(fog_and_clip.x * 0.30, 360.0);
    float t_aerial = clamp((d - aerial_start) / max(fog_and_clip.y - aerial_start, 1.0), 0.0, 1.0);
    float haze = smoothstep(0.0, 1.0, t_aerial) * 0.58;
    float fade_start = fog_and_clip.y * 0.85;
    float horizon_fade = smoothstep(fade_start, fog_and_clip.y, d);
    float f = clamp(max(haze, horizon_fade), 0.0, 1.0);
    rgb = mix(rgb, fog_color, f);

    vec4 color = vec4(max(rgb, vec3(0.0)), albedo.a);
#ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
#endif
    out_color = color;
#endif
}
