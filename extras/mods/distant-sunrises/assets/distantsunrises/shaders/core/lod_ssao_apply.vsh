#version 450
// Full-screen triangle (vertex ids 0..2 of the quad mesh) for the LOD SSAO composite.
void main() {
    int id = gl_VertexIndex;
    vec2 p = vec2((id << 1) & 2, id & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
