#version 450
// Far ring (`far_ring.rs`): one level of the seed clipmap, pulled from its toroidal sample ring.
// Geometry in far_ring_geom.glsl (shared with the shader-pack prelude in far_ring_gpu.rs).

layout(std140) uniform FarFrame {
    mat4 view_proj;   // camera-relative, jittered
    vec4 cam;         // x: camera y, y: near plane, z: LOD reach (blocks), w: curvature 1/(2R)
    vec4 fog;         // rgb: fog colour, w: height fog density at sea level (1/blocks)
    vec4 sun;         // xyz: direction to the sun, w: height fog falloff (1/blocks)
    vec4 misc;        // x: shading on, y: sun glow strength
    vec4 cam_xz;      // xy: camera x, z within its chunk (0..16)
    uvec4 vdrawn[52]; // chunks vanilla draws around the camera's (`render_bridge::vanilla_drawn_bits`)
};

layout(std140) uniform FarLevel {
    ivec4 slots;      // xy: ring slot of window sample (0, 0); zw: low byte of its sample i, j
    vec4 origin;      // xy: window sample (0, 0) minus the camera (blocks, x/z); z: spacing; w: level
    vec4 hole;        // window-space rectangle the finer level draws (x0, z0, x1, z1); x0 > x1: none
    vec4 blend;       // x, y: unused; z: vanilla reach (blocks)
    ivec4 fine;       // xy: window sample (0, 0) mod 512; z: 1 = hide cells in `hole` only over written finer tiles; w: 1 = GPU-resident (no sink)
    uvec4 finer_tiles[8]; // the finer level's written tiles, bit (tx & 31) + 32 * (tz & 31)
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
layout(location = 8) out vec2 tex;
layout(location = 9) flat out uint kind;
layout(location = 10) out float block_y;

#define FAR_SAMPLES samples
#define FAR_SLOTS slots
#define FAR_ORIGIN origin
#define FAR_HOLE hole
#define FAR_BLEND blend
#define FAR_CAM cam
#define FAR_FINE fine
#define FAR_TILES finer_tiles
#define FAR_CAMXZ cam_xz
#define FAR_VDRAWN vdrawn
#define FAR_SEABED true
#include <distantsunrises:far_ring_geom.glsl>

void main() {
    FarVertex v = far_ring_vertex(gl_VertexIndex);
    vec4 clip = view_proj * vec4(v.world, 1.0);
    clip.z = cam.y; // reversed depth over an infinite far plane: depth = near / w
    // Dropped quads collapse to a point instead of rasterizing only to be discarded.
    gl_Position = v.cull ? vec4(0.0, 0.0, 0.0, 1.0) : clip;

    rel_pos = v.world;
    albedo = v.albedo;
    normal = v.normal;
    shade = v.face;
    valid = v.keep ? 1.0 : 0.0;
    window = vec2(0.0);
    water = v.water ? 1.0 : 0.0;
    tex = v.tex;
    kind = v.kind;
    block_y = v.block_y;
    sky_light = textureLod(Lightmap, vec2(0.5, 15.5) / 16.0, 0.0).rgb;
}
