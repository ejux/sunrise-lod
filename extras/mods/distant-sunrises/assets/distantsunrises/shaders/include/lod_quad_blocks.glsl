// The quad pipelines' set-1 blocks (`render_bridge::quad_layout`).
layout(std140) uniform QuadParams {
    mat4 view_proj;  // camera-relative
    ivec4 cam_base;  // camera block position >> 5
    vec4 cam_sub;    // xyz: camera minus cam_base * 32; w: near plane
    vec4 fog_clip;   // far ring off: fog start, fog end, clip, spherical; on: density, falloff, clip, -reach
    vec4 fog_color;
    vec4 misc;       // x: face shading on, y: vanilla mask (chunks), z: camera y (blocks), w: GPU far ring water past (blocks)
    vec4 far;        // x: far-ring fog start (blocks; <= 0: from the camera)
    // Chunk columns vanilla draws, around the camera's chunk: bit (dz + 40) * 81 + (dx + 40)
    // (`render_bridge::vanilla_drawn_bits`).
    uvec4 vdrawn[52];
} ds_q;
layout(std430) readonly buffer Quads { uvec2 quads[]; } ds_quads;
layout(std430) readonly buffer Owners { uint owners[]; } ds_owners;
layout(std430) readonly buffer Sections { uint sections[]; } ds_sections;
layout(std430) readonly buffer Models { uint models[]; } ds_models;
layout(std430) readonly buffer Tints { uint tints[]; } ds_tints;
uniform sampler2D Lightmap;
uniform sampler2D BlockAtlas;
