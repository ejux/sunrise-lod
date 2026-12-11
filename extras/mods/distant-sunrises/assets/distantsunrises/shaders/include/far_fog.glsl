// Exponential height fog shared by the far ring and the LOD quads while the far ring is on, so
// both fade alike across their seam. Density `a * exp(-b * (y - 63))` per block, integrated along
// the ray from the camera (height `cam_y`) to `rel` (camera-relative); the scattered light is the
// sky's (`scatter`), warmed towards the sun by `glow`. No band at the horizon: distant land just
// thins into the sky colour.
vec3 apply_far_fog(vec3 rgb, vec3 rel, float cam_y, float a, float b, vec3 scatter, vec3 sun_dir,
                   float glow) {
    float dist = length(rel);
    float dy = rel.y;
    float base = a * exp(-b * (cam_y - 63.0));
    float k = b * dy;
    float path = abs(k) < 1e-4 ? 1.0 : (1.0 - exp(-k)) / k;
    float depth = base * dist * path;
    float f = 1.0 - exp(-max(depth, 0.0));
    vec3 v = rel / max(dist, 1e-3);
    float toward = pow(max(dot(v, sun_dir), 0.0), 6.0) * clamp(sun_dir.y * 4.0 + 0.3, 0.0, 1.0);
    vec3 light = mix(scatter, scatter * vec3(1.35, 1.12, 0.85), clamp(toward * glow, 0.0, 1.0));
    return mix(rgb, light, f);
}
