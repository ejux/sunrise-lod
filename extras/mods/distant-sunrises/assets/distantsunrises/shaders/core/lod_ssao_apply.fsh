#version 450
// Multiplies the frame by the half-resolution LOD ambient occlusion: with translucent blending,
// alpha 1 - ao and black leaves dst * ao.
uniform sampler2D SsaoTex;

layout(location = 0) out vec4 out_color;

void main() {
    vec2 uv = gl_FragCoord.xy / (vec2(textureSize(SsaoTex, 0)) * 2.0);
    float ao = texture(SsaoTex, uv).r;
    out_color = vec4(0.0, 0.0, 0.0, 1.0 - clamp(ao, 0.0, 1.0));
}
