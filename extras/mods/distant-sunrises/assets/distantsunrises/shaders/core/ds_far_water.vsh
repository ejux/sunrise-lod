#version 450
// Far ring water surface (`far_ring_gpu.rs`, translucent, no shader pack): the top of every water
// cell at sea level, over the sea floor the opaque pass draws. Drawn with an index buffer of cell
// tops only (vertex ids as ds_far_ring.vsh).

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
layout(location = 2) flat out float valid;
layout(location = 3) flat out float floor_depth;
layout(location = 4) flat out uint kind;
layout(location = 5) out vec3 sky_light;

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
    // Sea level, offset as the opaque pass offsets the cell (a block under, curvature).
    vec3 world = v.world + vec3(0.0, FAR_SEA_TOP - v.height, 0.0);
    vec4 clip = view_proj * vec4(world, 1.0);
    clip.z = cam.y;
    // Tops only: keep and water are the same at all four corners, so land cells (most of the
    // ring) collapse here instead of covering the screen at sea level and discarding.
    bool shown = v.keep && v.water;
    gl_Position = shown ? clip : vec4(0.0, 0.0, 0.0, 1.0);
    rel_pos = world;
    albedo = v.albedo;
    valid = shown ? 1.0 : 0.0;
    floor_depth = FAR_SEA_TOP - v.height;
    kind = v.kind;
    sky_light = textureLod(Lightmap, vec2(0.5, 15.5) / 16.0, 0.0).rgb;
}
