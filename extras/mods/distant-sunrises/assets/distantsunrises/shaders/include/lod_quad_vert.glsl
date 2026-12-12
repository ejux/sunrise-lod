// Vertex stage of the arena quad pipelines (`core/lod_quad*.vsh`).
#include <distantsunrises:lod_quad_blocks.glsl>
#include <distantsunrises:lod_quad_geom.glsl>

layout(location = 0) out vec3 rel_pos;
layout(location = 1) out vec2 uv;
layout(location = 2) flat out uvec4 ids;   // model, face, biome, level
layout(location = 3) flat out vec3 light;  // lightmap colour at the quad's light
layout(location = 4) flat out uint sky;    // the quad's sky light

void main() {
    LodVertex v = lod_vertex(uint(gl_VertexIndex));
    vec4 clip = ds_q.view_proj * vec4(v.rel, 1.0);
    clip.z = ds_q.cam_sub.w; // reversed depth over an infinite far plane: depth = near / w
    gl_Position = clip;
    rel_pos = v.rel;
    uv = v.uv;
    ids = uvec4(v.model, v.face, v.biome, v.level);
    sky = v.sky_light;
    light = textureLod(Lightmap, (vec2(v.block_light, v.sky_light) + 0.5) / 16.0, 0.0).rgb;
}
