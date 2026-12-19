#version 450
// GPU far-terrain sampling: the generator's terrain surface (a refined FINDTOP over
// `sloped_cheese`, see `far_surface_sampler` in the engine's generator.rs) and the noise biome at it, for a side x side grid `step` blocks apart. The tables come from
// `sunrise_core::density::export` (a flattened density graph); `export_eval.rs` is the CPU
// reference of this file and must be kept line for line in step with it.
// 64-bit fixed point (16.48, modulo 2^16) is a uvec2 (x = low word, y = high word).
layout(local_size_x = 64) in;

layout(std140) uniform GenParams {
    ivec4 grid;      // x0, z0, step, side
    vec4 band;       // x: band limit (cycles per block), 0 = none
    uvec4 surface;   // set start, set end, FINDTOP root, first corner in Corners (ring cells of 16+)
    uvec4 climate;   // set start, set end, entry count, climate tree root (in Entries words)
    uvec4 roots_a;   // climate roots 0-3
    uvec4 roots_b;   // climate roots 4-5, clamp min y, clamp max y (as two's complement)
    uvec4 zoom;      // zoom seed: x = high word, y = low word; z = first sample, w = sample count
    ivec4 ring;      // x: 1 = write far-ring samples into a level ring, 2 = corner heights only
                     // (one f32 each into Out, for the ring cells that read them); y, z: sample
                     // i, j of the first
    // Surface rules (`export_rules`, 0 words = none): rule code at rules_a.x in Prog (rule and
    // condition offsets relative to it), noise set [rules_a.y, rules_a.z), rules_a.w noise roots
    // at rules_d.x in Prog. rules_b: preliminary node, its offset (f32 bits), block x biome colour
    // table and bands (Lut words). rules_c: temperatures (Lut words), biome count, default block,
    // sea level. rules_d: noise roots, lattice cell x, z (for steepness), snow and ice colour
    // words (Lut, 0 = no freezing).
    uvec4 rules_a;
    uvec4 rules_b;
    uvec4 rules_c;
    uvec4 rules_d;
    // Exact column tops (`SurfaceProgram::exact`, `exact_top` below), for point samples:
    // exact_a: lattice set start, end, block set start, end. exact_b: block root, slot count,
    // cell x | y << 8 | z << 16, 1 = on. exact_c, exact_d: lattice root of slots 0-7.
    uvec4 exact_a;
    uvec4 exact_b;
    uvec4 exact_c;
    uvec4 exact_d;
};

layout(std430) readonly buffer Prog { uint prog[]; };
layout(std430) readonly buffer Entries { int entries[]; };
layout(std430) buffer Out { uint outv[]; };
// Far-ring colours, 8 words per biome (`far_gen_gpu::lut_words`).
layout(std430) readonly buffer Lut { uint lut[]; };
// Corner heights of the ring job's cells (16 blocks or more), written by its corner pass
// (`ring.x == 2`): (side + 1) per row, from the cell (0, 0)'s -x -z corner.
layout(std430) readonly buffer Corners { float corners[]; };

const uint NODE_WORDS = 8u;
const uint LAYER_WORDS = 16u;
const uint NONE = 0xFFFFFFFFu;

float v[256];
// The current block's interpolated slot values (`op::SLOT`, exact tops).
float slot_v[8];

uint sec(uint i) { return prog[i]; }
float pf(uint at) { return uintBitsToFloat(prog[at]); }

uvec2 umul32(uint a, uint b) {
    uint a0 = a & 0xFFFFu, a1 = a >> 16, b0 = b & 0xFFFFu, b1 = b >> 16;
    uint p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint mid = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return uvec2((p00 & 0xFFFFu) | (mid << 16), p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16));
}
uvec2 mul64(uvec2 a, uvec2 b) {
    uvec2 p = umul32(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return p;
}
uvec2 add64(uvec2 a, uvec2 b) {
    uint lo = a.x + b.x;
    return uvec2(lo, a.y + b.y + (lo < a.x ? 1u : 0u));
}
uvec2 word64(uint at) { return uvec2(prog[at + 1u], prog[at]); }

int perm(uint base, int i) { return int(prog[base + uint(i & 255)]); }

float smoothstep6(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
// export_eval.rs `lerp`: a + t * (b - a). GLSL mix() may be a * (1 - t) + b * t, which rounds
// differently.
float lerp(float t, float a, float b) { return a + t * (b - a); }
// Rust f32 powf/ln for every input: GLSL pow is undefined for a negative base (and for 0 with a
// non-positive exponent), log for x <= 0.
// Functions, not consts: naga cannot fold a bitcast in a constant expression.
float nan_value() { return uintBitsToFloat(0x7FC00000u); }
float inf_value() { return uintBitsToFloat(0x7F800000u); }
float cpu_pow(float b, float e) {
    if (e == 0.0) return 1.0;
    if (b > 0.0) return pow(b, e);
    if (b == 0.0) return e > 0.0 ? 0.0 : inf_value();
    if (e != floor(e)) return nan_value();
    float r = pow(-b, e);
    return fract(abs(e) * 0.5) != 0.0 ? -r : r;
}
float cpu_ln(float x) { return x > 0.0 ? log(x) : (x == 0.0 ? -inf_value() : nan_value()); }

const vec3 GRAD[16] = vec3[16](
    vec3(1, 1, 0), vec3(-1, 1, 0), vec3(1, -1, 0), vec3(-1, -1, 0),
    vec3(1, 0, 1), vec3(-1, 0, 1), vec3(1, 0, -1), vec3(-1, 0, -1),
    vec3(0, 1, 1), vec3(0, -1, 1), vec3(0, 1, -1), vec3(0, -1, -1),
    vec3(1, 1, 0), vec3(0, -1, 1), vec3(-1, 1, 0), vec3(0, -1, -1));

// p.y is the gradients' Y, fade_y the fade's (they differ for smeared layers).
float perlin(uint perm_at, ivec3 cell, vec3 p, float fade_y) {
    uint base = sec(4) + perm_at * 256u;
    int a = perm(base, cell.x);
    int b = perm(base, cell.x + 1);
    int rows[4];
    rows[0] = perm(base, a + cell.y);
    rows[1] = perm(base, b + cell.y);
    rows[2] = perm(base, a + cell.y + 1);
    rows[3] = perm(base, b + cell.y + 1);
    float c[8];
    for (int i = 0; i < 8; i++) {
        vec3 g = GRAD[perm(base, rows[i & 3] + cell.z + (i >> 2)) & 15];
        c[i] = g.x * (p.x - float(i & 1)) + g.y * (p.y - float((i >> 1) & 1))
             + g.z * (p.z - float((i >> 2) & 1));
    }
    float fx = smoothstep6(p.x), fy = smoothstep6(fade_y), fz = smoothstep6(p.z);
    float l0 = lerp(fy, lerp(fx, c[0], c[1]), lerp(fx, c[2], c[3]));
    float l1 = lerp(fy, lerp(fx, c[4], c[5]), lerp(fx, c[6], c[7]));
    return l0 + fz * (l1 - l0);
}

// One axis of a layer: x = cell (low byte), y = fraction bits (24 of them).
uvec2 axis_fixed(int coordinate, uvec2 scale, uvec2 offset, float shift) {
    uvec2 xs = uvec2(uint(coordinate), coordinate < 0 ? 0xFFFFFFFFu : 0u);
    uvec2 r = add64(mul64(xs, scale), offset);
    if (shift != 0.0) {
        float ip = floor(shift);
        float fp = shift - ip;
        uint f24 = uint(fp * 16777216.0);
        r = add64(r, uvec2((f24 & 0xFFu) << 24, ((uint(int(ip)) & 0xFFFFu) << 16) | (f24 >> 8)));
    }
    return uvec2((r.y >> 16) & 255u, ((r.y & 0xFFFFu) << 8) | (r.x >> 24));
}

float noise_node(uint at, ivec3 pos, vec3 shifts, float limit) {
    uint first = prog[at + 1u], count = prog[at + 2u], flags = prog[at + 3u];
    float xz = pf(at + 4u), post = pf(at + 5u);
    bool swap = (flags & 2u) != 0u;
    bool banded = (flags & 1u) != 0u && limit > 0.0 && xz != 0.0;
    float total = 0.0;
    for (uint l = 0u; l < count; l++) {
        uint la = sec(3) + (first + l) * LAYER_WORDS;
        float freq = pf(la + 2u);
        float weight = 1.0;
        if (banded) {
            weight = clamp(2.0 - freq / (limit / xz), 0.0, 1.0);
            if (weight == 0.0) continue;
        }
        uvec2 sxz = word64(la + 3u), sy = word64(la + 5u);
        uvec2 ox = word64(la + 7u), oy = word64(la + 9u), oz = word64(la + 11u);
        uvec2 a, b, c;
        if (swap) {
            a = axis_fixed(pos.z, sxz, ox, 0.0);
            b = axis_fixed(pos.x, sy, oy, 0.0);
            c = axis_fixed(0, uvec2(0u), oz, 0.0);
        } else {
            a = axis_fixed(pos.x, sxz, ox, shifts.x * freq);
            b = axis_fixed(pos.y, sy, oy, shifts.y * freq);
            c = axis_fixed(pos.z, sxz, oz, shifts.z * freq);
        }
        vec3 frac = vec3(float(a.y), float(b.y), float(c.y)) / 16777216.0;
        float fade_y = frac.y;
        float smear = pf(la + 13u);
        if (smear != 0.0 && !swap) {
            // Smeared layer (legacy blended noise): vanilla's Y fudge, in fudge steps.
            float steps = float(pos.y) * pf(la + 14u);
            float limited = (steps >= 0.0 && steps * smear < fade_y) ? steps : fade_y / smear;
            frac.y = fade_y - floor(limited + 1e-7) * smear;
        }
        total += weight * pf(la + 1u) * perlin(prog[la], ivec3(a.x, b.x, c.x), frac, fade_y);
    }
    return total * post;
}

float spline_eval(uint root, uint base) {
    uint st_at[8];
    int st_phase[8];
    int st_first[8];
    float st_input[8];
    float st_left[8];
    int sp = 0;
    st_at[0] = root;
    st_phase[0] = 0;
    float ret = 0.0;
    uint sbase = sec(1);
    while (sp >= 0) {
        uint a = sbase + st_at[sp];
        if (prog[a] == 0u) {
            ret = pf(a + 1u);
            sp--;
            continue;
        }
        uint n = prog[a + 2u];
        if (st_phase[sp] == 0) {
            float input_v = v[prog[a + 1u] - base];
            int first = 0;
            int remaining = int(n);
            while (remaining != 0) {
                int half_n = remaining / 2;
                int middle = first + half_n;
                if (input_v < pf(a + 3u + uint(middle) * 3u)) {
                    remaining = half_n;
                } else {
                    first = middle + 1;
                    remaining -= half_n + 1;
                }
            }
            st_input[sp] = input_v;
            st_first[sp] = first;
            int pick = (first == 0) ? 0 : ((first == int(n)) ? first - 1 : first - 1);
            st_phase[sp] = (first == 0 || first == int(n)) ? 3 : 1;
            sp++;
            st_at[sp] = prog[a + 5u + uint(pick) * 3u];
            st_phase[sp] = 0;
            continue;
        }
        int first = st_first[sp];
        if (st_phase[sp] == 1) {
            st_left[sp] = ret;
            st_phase[sp] = 2;
            sp++;
            st_at[sp] = prog[a + 5u + uint(first) * 3u];
            st_phase[sp] = 0;
            continue;
        }
        if (st_phase[sp] == 3) {
            int pick = (first == 0) ? 0 : first - 1;
            float derivative = pf(a + 4u + uint(pick) * 3u);
            float loc = pf(a + 3u + uint(pick) * 3u);
            ret = (derivative == 0.0) ? ret : ret + derivative * (st_input[sp] - loc);
            sp--;
            continue;
        }
        // phase 2: both children known
        float l_loc = pf(a + 3u + uint(first - 1) * 3u), l_der = pf(a + 4u + uint(first - 1) * 3u);
        float r_loc = pf(a + 3u + uint(first) * 3u), r_der = pf(a + 4u + uint(first) * 3u);
        float lv = st_left[sp], rv = ret;
        float width = r_loc - l_loc;
        float alpha = (st_input[sp] - l_loc) / width;
        float left_correction = l_der * width - (rv - lv);
        float right_correction = -r_der * width + (rv - lv);
        float linear = lv + alpha * (rv - lv);
        float correction = left_correction + alpha * (right_correction - left_correction);
        ret = linear + (alpha * (1.0 - alpha)) * correction;
        sp--;
    }
    return ret;
}

ivec3 apply_ctx(uint ctx, ivec3 pos) {
    if (ctx == 0u) return pos;
    uint at = sec(5) + ctx * 6u;
    ivec3 outp = pos;
    for (int ax = 0; ax < 3; ax++) {
        int mode = int(prog[at + uint(ax)]);
        int value = int(prog[at + 3u + uint(ax)]);
        int m = mode & 255;
        if (m == 1) {
            outp[ax] = value;
        } else if (m == 2) {
            int q = pos[ax] / value;
            if (pos[ax] % value != 0 && pos[ax] < 0) q--;
            outp[ax] = q * value + (mode >> 8) * value;
        }
    }
    return outp;
}

int rem_euclid(int a, int m) {
    int r = a - (a / m) * m;
    return r < 0 ? r + abs(m) : r;
}

float eval_node(uint n, uint s0, ivec3 pos, float limit) {
    uint nodes = sec(0), aux = sec(2);
    uint at = nodes + n * NODE_WORDS;
    uint head = prog[at];
    ivec3 p = apply_ctx(head >> 12, pos);
    uint o = head & 255u;
    float r = nan_value();
    if (o == 0u) {
        r = pf(at + 1u);
    } else if (o == 1u) {
        int coordinate = p[int(prog[at + 1u])];
        int from = int(prog[at + 3u]), to = int(prog[at + 4u]);
        int period = to - from;
        int distance;
        if (prog[at + 2u] == 0u) {
            distance = clamp(coordinate, min(from, to), max(from, to)) - from;
        } else {
            int delta = coordinate - from;
            // Rust div_euclid / rem_euclid: rem in [0, |period|) for either sign of period.
            int cycle = delta / period;
            int rem = delta - cycle * period;
            if (rem < 0) { cycle -= period > 0 ? 1 : -1; rem += abs(period); }
            distance = (prog[at + 2u] == 2u && (cycle & 1) != 0) ? period - rem : rem;
        }
        r = pf(at + 5u) + float(distance) * pf(at + 6u);
    } else if (o == 2u) {
        uint a = aux + prog[at + 6u];
        vec3 sh = vec3(0.0);
        if (prog[a] != NONE) sh.x = v[prog[a] - s0];
        if (prog[a + 1u] != NONE) sh.y = v[prog[a + 1u] - s0];
        if (prog[a + 2u] != NONE) sh.z = v[prog[a + 2u] - s0];
        r = noise_node(at, p, sh, limit);
    } else if (o == 3u) {
        float x = v[prog[at + 1u] - s0];
        uint kind = prog[at + 2u];
        float q0 = pf(at + 3u), q1 = pf(at + 4u), q2 = pf(at + 5u), q3 = pf(at + 6u);
        if (kind == 0u) r = abs(x);
        else if (kind == 1u) r = -x;
        else if (kind == 2u) r = x * x;
        else if (kind == 3u) r = x * x * x;
        else if (kind == 4u) r = x < 0.0 ? nan_value() : sqrt(x);
        else if (kind == 5u) r = cpu_ln(x);
        else if (kind == 6u) r = cpu_pow(q0, x);
        else if (kind == 7u) r = cpu_pow(x, q0);
        else if (kind == 8u) r = 1.0 / x;
        else if (kind == 9u) r = (x == 0.0) ? x : sign(x);
        else if (kind == 10u) { float c = clamp(x, -1.0, 1.0); r = c / 2.0 - c * c * c / 24.0; }
        else if (kind == 11u) r = x > 0.0 ? x : x * q0;
        else if (kind == 12u) r = x + q0;
        else if (kind == 13u) r = q0 - x;
        else if (kind == 14u) r = x * q0;
        else if (kind == 15u) r = q0 / x;
        else if (kind == 16u) r = min(x, q0);
        else if (kind == 17u) r = max(x, q0);
        else if (kind == 18u) r = (x >= q0 && x < q1) ? q2 : q3;
        else r = x < q0 ? q0 : min(x, q1);
    } else if (o == 4u) {
        float l = v[prog[at + 1u] - s0], rr = v[prog[at + 2u] - s0];
        uint kind = prog[at + 3u];
        if (kind == 0u) r = l + rr;
        else if (kind == 1u) r = l - rr;
        else if (kind == 2u) r = (l == 0.0) ? 0.0 : l * rr;
        else if (kind == 3u) r = (l == 0.0) ? 0.0 : l / rr;
        else if (kind == 4u) r = min(l, rr);
        else r = max(l, rr);
    } else if (o == 5u) {
        float x = v[prog[at + 1u] - s0];
        r = (x >= pf(at + 4u) && x < pf(at + 5u)) ? v[prog[at + 2u] - s0] : v[prog[at + 3u] - s0];
    } else if (o == 6u) {
        float al = v[prog[at + 1u] - s0];
        float f = v[prog[at + 2u] - s0], s = v[prog[at + 3u] - s0];
        r = al == 0.0 ? f : (al == 1.0 ? s : f + al * (s - f));
    } else if (o == 7u) {
        float x = v[prog[at + 1u] - s0];
        uint a = aux + prog[at + 2u];
        uint count = prog[a];
        uint pick = count;
        for (uint t = 0u; t < count; t++) {
            if (x < pf(a + 1u + t)) { pick = t; break; }
        }
        r = v[prog[a + 1u + count + pick] - s0];
    } else if (o == 8u) {
        r = spline_eval(prog[at + 1u], s0);
    } else if (o == 9u) {
        float x = v[prog[at + 1u] - s0];
        uint mode = prog[at + 3u];
        float m = prog[at + 2u] == NONE ? 1.0 : v[prog[at + 2u] - s0];
        float y = (m == 0.0) ? x : x / m;
        float q = mode == 0u ? floor(y) : (mode == 1u ? floor(y + 0.5) : (mode == 2u ? ceil(y) : trunc(y)));
        r = (m == 0.0) ? x : q * m;
    } else if (o == 10u) {
        r = cpu_pow(v[prog[at + 1u] - s0], v[prog[at + 2u] - s0]);
    } else if (o == 13u) {
        r = slot_v[prog[at + 1u]];
    } else if (o == 12u) {
        int cx = int(prog[at + 5u]), cz = int(prog[at + 6u]);
        float ax = float(rem_euclid(p.x, cx)) / float(cx);
        float az = float(rem_euclid(p.z, cz)) / float(cz);
        float x0 = lerp(ax, v[prog[at + 1u] - s0], v[prog[at + 2u] - s0]);
        float x1 = lerp(ax, v[prog[at + 3u] - s0], v[prog[at + 4u] - s0]);
        r = x0 + az * (x1 - x0);
    }
    return r;
}

// Evaluates the Y-dependent nodes of [start, end) at `pos` (the inner loop of a FINDTOP search).
void run_dep(uint start, uint end, uint s0, ivec3 pos, float limit) {
    uint nodes = sec(0);
    for (uint n = start; n < end; n++) {
        if (((prog[nodes + n * NODE_WORDS] >> 8) & 1u) != 0u) v[n - s0] = eval_node(n, s0, pos, limit);
    }
}

// All nodes of [s0, s1) at `pos`; FINDTOP nodes search downward from their upper bound.
void run(uint s0, uint s1, ivec3 pos, float limit) {
    uint nodes = sec(0);
    for (uint n = s0; n < s1; n++) {
        uint at = nodes + n * NODE_WORDS;
        float r;
        if ((prog[at] & 255u) == 11u) {
            uint density = prog[at + 1u], start = prog[at + 5u];
            int lower = int(prog[at + 3u]), cell = int(prog[at + 4u]);
            int y = int(floor(v[prog[at + 2u] - s0] / float(cell))) * cell;
            // Refined search (word 6): the zero crossing inside the found cell, linear in Y.
            bool refine = prog[at + 6u] != 0u;
            bool has_above = false;
            float above = 0.0;
            r = float(lower);
            if (y > lower) {
                for (int it = 0; it < 512 && y >= lower && !(refine && y == lower); it++) {
                    run_dep(start, n, s0, ivec3(pos.x, y, pos.z), limit);
                    float d = v[density - s0];
                    if (d > 0.0) {
                        r = refine && has_above ? float(y) + float(cell) * d / (d - above) : float(y);
                        break;
                    }
                    above = d;
                    has_above = true;
                    y -= cell;
                }
            }
        } else {
            r = eval_node(n, s0, pos, limit);
        }
        v[n - s0] = r;
    }
}

// ---- exact column tops (`Tables::exact_top` in export_eval.rs, line for line) ----
const int EXACT_NONE = -2147483647;
float row_lo[32];
float row_up[32];
float exact_vals[64];

ivec3 exact_cell() {
    uint w = exact_b.z;
    return ivec3(int(w & 255u), int((w >> 8) & 255u), int((w >> 16) & 255u));
}
uint exact_root(uint k) { return k < 4u ? exact_c[k] : exact_d[k - 4u]; }

// Slot k's value at the 4 X/Z corners (index dx + 2 dz) of lattice row `y`, into row_lo.
void exact_row(int x0, int y, int z0, ivec3 cell) {
    for (uint c = 0u; c < 4u; c++) {
        run(exact_a.x, exact_a.y, ivec3(x0 + int(c & 1u) * cell.x, y, z0 + int(c >> 1u) * cell.z), 0.0);
        for (uint k = 0u; k < exact_b.y; k++) row_lo[k * 4u + c] = v[exact_root(k) - exact_a.x];
    }
}

// `Tables::exact_walk`: the top from `start`'s cell down, and whether it was in that first cell.
int exact_walk(int x, int z, int start, int min_y, out bool in_first) {
    ivec3 cell = exact_cell();
    vec3 inv = vec3(1.0) / vec3(cell);
    int x0 = x - rem_euclid(x, cell.x), z0 = z - rem_euclid(z, cell.z);
    float ax = float(x - x0) * inv.x;
    float az = float(z - z0) * inv.z;
    int bottom = start - rem_euclid(start, cell.y);
    exact_row(x0, bottom + cell.y, z0, cell);
    for (uint i = 0u; i < 32u; i++) row_up[i] = row_lo[i];
    in_first = false;
    bool first = true;
    for (int guard = 0; guard < 256 && bottom >= min_y; guard++) {
        exact_row(x0, bottom, z0, cell);
        for (uint k = 0u; k < exact_b.y; k++) {
            uint b = k * 4u;
            // `fill_cell`'s blend: Z, then X, then up Y by repeated addition.
            float z00 = row_lo[b] + az * (row_lo[b + 2u] - row_lo[b]);
            float z01 = row_up[b] + az * (row_up[b + 2u] - row_up[b]);
            float z10 = row_lo[b + 1u] + az * (row_lo[b + 3u] - row_lo[b + 1u]);
            float z11 = row_up[b + 1u] + az * (row_up[b + 3u] - row_up[b + 1u]);
            float low = z00 + ax * (z10 - z00);
            float high = z01 + ax * (z11 - z01);
            float inc = (high - low) * inv.y;
            float value = low + inc * 0.0;
            for (int j = 0; j < cell.y; j++) {
                exact_vals[k * 8u + uint(j)] = value;
                value = value + inc;
            }
        }
        for (int j = cell.y - 1; j >= 0; j--) {
            for (uint k = 0u; k < exact_b.y; k++) slot_v[k] = exact_vals[k * 8u + uint(j)];
            run(exact_a.z, exact_a.w, ivec3(x, bottom + j, z), 0.0);
            if (v[exact_b.x - exact_a.z] > 0.0) {
                in_first = first;
                return bottom + j + 1;
            }
        }
        first = false;
        for (uint i = 0u; i < 32u; i++) row_up[i] = row_lo[i];
        bottom -= cell.y;
    }
    return EXACT_NONE;
}

// `Tables::exact_top`: ground in the first cell may go on above `start`, then from the top.
int exact_top(int x, int z, int start) {
    int min_y = int(roots_b.z), max_y = int(roots_b.w), cy = exact_cell().y;
    bool in_first;
    int top = exact_walk(x, z, start, min_y, in_first);
    if (in_first && start - rem_euclid(start, cy) < max_y - rem_euclid(max_y, cy)) {
        top = exact_walk(x, z, max_y, min_y, in_first);
    }
    return top;
}

// The surface height the surface node set leaves in `v` after `run(surface.x, surface.y, ..)`.
float surface_from_v() { return v[surface.z - surface.x]; }

// ---- biome zoom (BiomeZoom::quart_at_block) ----
const uvec2 LCG_A = uvec2(0x4C957F2Du, 0x5851F42Du);
const uvec2 LCG_B = uvec2(0xF767814Fu, 0x14057B7Eu);

uvec2 lcg(uvec2 m) {
    return mul64(m, add64(mul64(m, LCG_A), LCG_B));
}
uvec2 i64_of(int v) { return uvec2(uint(v), v < 0 ? 0xFFFFFFFFu : 0u); }
float fiddle(uvec2 m) {
    uint bits = ((m.x >> 24) | (m.y << 8)) & 1023u;
    return (float(bits) / 1024.0 - 0.5) * 0.9;
}

ivec3 quart_at_block(ivec3 block) {
    ivec3 shifted = block - 2;
    ivec3 base = shifted >> 2;
    vec3 frac = vec3(shifted & 3) / 4.0;
    uvec2 seed = uvec2(uint(zoom.y), uint(zoom.x));
    uvec2 root = lcg(seed);
    uvec2 cx0 = i64_of(base.x), cy0 = i64_of(base.y), cz0 = i64_of(base.z);
    ivec3 selected = base;
    float best = 1.0e30;
    for (int cx = 0; cx < 2; cx++) {
        uvec2 m0 = add64(root, add64(cx0, uvec2(uint(cx), 0u)));
        for (int cy = 0; cy < 2; cy++) {
            uvec2 m1 = add64(lcg(m0), add64(cy0, uvec2(uint(cy), 0u)));
            for (int cz = 0; cz < 2; cz++) {
                uvec2 m2 = add64(lcg(m1), add64(cz0, uvec2(uint(cz), 0u)));
                uvec2 m3 = add64(lcg(m2), add64(cx0, uvec2(uint(cx), 0u)));
                uvec2 m4 = add64(lcg(m3), add64(cy0, uvec2(uint(cy), 0u)));
                uvec2 m5 = add64(lcg(m4), add64(cz0, uvec2(uint(cz), 0u)));
                uvec2 m6 = add64(lcg(m5), seed);
                uvec2 m7 = add64(lcg(m6), seed);
                float dx = frac.x - float(cx) + fiddle(m5);
                float dy = frac.y - float(cy) + fiddle(m6);
                float dz = frac.z - float(cz) + fiddle(m7);
                float d = dz * dz + dy * dy + dx * dx;
                if (best > d) {
                    best = d;
                    selected = base + ivec3(cx, cy, cz);
                }
            }
        }
    }
    return selected;
}

// The squared distance (saturating, as the linear scan) from target t (offset target 0) to the
// box of the climate tree node at word `at`: a lower bound for every entry under it, and an
// entry's own fitness at a leaf.
uint box_fit(uint at, int t[6]) {
    uint fit = 0u;
    for (int i = 0; i < 7; i++) {
        int ti = i < 6 ? t[i] : 0;
        int lo = entries[at + uint(i) * 2u], hi = entries[at + uint(i) * 2u + 1u];
        int d = max(ti - hi, max(lo - ti, 0));
        uint ud = uint(min(d, 65535));
        uint sq = ud * ud;
        fit = (fit > 0xFFFFFFFFu - sq) ? 0xFFFFFFFFu : fit + sq;
    }
    return fit;
}

// Branch and bound over the climate tree (`far_gen_gpu::climate_tree`), depth first, nearest
// child first, so the first leaf is a good guess; a child goes on the stack only while its box
// could still hold a better (or equal, lower-index) entry.
int biome_search(int t[6]) {
    uint root = climate.w;
    uint best = 0xFFFFFFFFu;
    int best_e = 0;
    uint st_node[40];
    uint st_fit[40];
    int sp = 0;
    st_node[0] = root;
    st_fit[0] = 0u;
    sp = 1;
    while (sp > 0) {
        sp--;
        uint a = st_node[sp], f = st_fit[sp];
        if (f > best) continue;
        int count = entries[a + 15u];
        if (count == 0) {
            int e = entries[a + 14u];
            if (f < best || e < best_e) { best = f; best_e = e; }
            continue;
        }
        uint first = root + uint(entries[a + 14u]) * 16u;
        uint cn[6];
        uint cf[6];
        int m = 0;
        for (int c = 0; c < count; c++) {
            uint n = first + uint(c) * 16u;
            uint fc = box_fit(n, t);
            if (fc > best) continue;
            // Insert sorted by fit, largest first, so the nearest is pushed last (popped first).
            int k = m++;
            while (k > 0 && cf[k - 1] < fc) { cf[k] = cf[k - 1]; cn[k] = cn[k - 1]; k--; }
            cf[k] = fc;
            cn[k] = n;
        }
        for (int k = 0; k < m && sp < 40; k++) { st_node[sp] = cn[k]; st_fit[sp] = cf[k]; sp++; }
    }
    return best_e;
}

// The biome from the climate node set `run` left in `v` (at `quart_at_block(block) << 2`).
uint biome_from_climate() {
    uint roots[6] = uint[6](roots_a.x, roots_a.y, roots_a.z, roots_a.w, roots_b.x, roots_b.y);
    int t[6];
    for (int i = 0; i < 6; i++) {
        float f = v[roots[i] - climate.x] * 10000.0;
        t[i] = int(clamp(f, -2.0e9, 2.0e9));
    }
    if (ring.w == 2) return uint(entries[13u] + (t[0] & 1));  // cost switch: noises, no search
    if (climate.w != 0u) return uint(entries[uint(biome_search(t)) * 14u + 13u]);
    uint best_fit = 0xFFFFFFFFu;
    int best = 0;
    for (uint e = 0u; e < climate.z; e++) {
        uint b = e * 14u;
        uint fit = uint(entries[b + 12u] * entries[b + 12u]);
        for (int i = 0; i < 6; i++) {
            int lo = entries[b + uint(i) * 2u], hi = entries[b + uint(i) * 2u + 1u];
            int d = max(t[i] - hi, max(lo - t[i], 0));
            uint ud = uint(min(d, 65535));
            uint sq = ud * ud;
            fit = (fit > 0xFFFFFFFFu - sq) ? 0xFFFFFFFFu : fit + sq;
        }
        if (fit < best_fit) {
            best_fit = fit;
            best = int(e);
        }
    }
    return uint(entries[uint(best) * 14u + 13u]);
}

// ---- far-ring samples (`far_ring::color_sample`, `Sample::gpu_words`) ----
const int RING_SIDE = 511;
const float SEA_TOP = 63.0;

vec3 lut_rgb(uint c) { return vec3(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u)); }
uint pack_rgb(vec3 c) {
    uvec3 u = uvec3(clamp(round(c), 0.0, 255.0));
    return u.x | (u.y << 8) | (u.z << 16);
}

// ---- stand-in canopy (`canopy::canopy_run`, kept in step with it) ----
uint canopy_hash(int x, int z, uint salt) {
    uint h = (uint(x) * 0x9E3779B1u) ^ (uint(z) * 0x85EBCA77u) ^ salt;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    return h ^ (h >> 15);
}
int floor_div(int a, int b) {
    int q = a / b;
    return (q * b != a && a < 0) ? q - 1 : q;
}
// Whether a crown covers the step-wide column at (bx, bz); shape = spacing | radius << 8.
bool canopy_covered(uint shape, float cover, int bx, int bz, int step) {
    if (step >= 4) return float(canopy_hash(bx, bz, 0x51EDu) >> 8) / 16777216.0 < cover;
    int s = int(shape & 255u), r = int((shape >> 8) & 255u);
    if (s == 0) return false;
    int cx = floor_div(bx, s), cz = floor_div(bz, s);
    for (int ox = -1; ox <= 1; ox++) {
        for (int oz = -1; oz <= 1; oz++) {
            int gx = cx + ox, gz = cz + oz;
            uint h = canopy_hash(gx, gz, 0x7EE5u);
            int dx = abs(bx - (gx * s + int(h % uint(s))));
            int dz = abs(bz - (gz * s + int((h >> 8) % uint(s))));
            if (dx <= r && dz <= r && !(dx == r && dz == r)) return true;
        }
    }
    return false;
}

// ---- surface rules (`export_rules::SurfaceRules::top_block`, kept in step with it) ----
const uint R_BLOCK = 0u, R_SEQUENCE = 1u, R_CONDITION = 2u, R_BANDS = 3u;
const uint C_BIOME = 0u, C_NOISE = 1u, C_Y_ABOVE = 2u, C_WATER = 3u, C_STONE_DEPTH = 4u,
    C_GRADIENT = 5u, C_NOT = 6u, C_HOLE = 7u, C_STEEP = 8u, C_TEMPERATURE = 9u,
    C_ABOVE_PRELIMINARY = 10u, C_CONSTANT = 11u;
const int INT_MIN = -2147483647 - 1;

float rule_noise[32];
uint last_rule_block = 0u;
struct RuleColumn {
    int x;
    int y;
    int z;
    uint biome;
    int water_height;
    int depth;
    float preliminary;
    float level;
    float limit;
    int steep; // -1 unknown, 0, 1
};

uint rc(uint i) { return prog[rules_a.x + i]; }
int rci(uint i) { return int(prog[rules_a.x + i]); }

uint column_hash(int x, int z, uint salt) { return canopy_hash(x, z, salt); }
float column_random(int x, int z, uint salt) { return float(column_hash(x, z, salt) >> 8) / 16777216.0; }

bool cold_enough(uint biome, int y) {
    if (biome >= rules_c.y) return false;
    float base = uintBitsToFloat(lut[rules_c.x + biome * 2u]);
    float frozen = uintBitsToFloat(lut[rules_c.x + biome * 2u + 1u]);
    int snow_line = int(rules_c.w) + 17;
    float t = y > snow_line ? base - float(y - snow_line) * 0.05 / 40.0 : base;
    return t < 0.15 || (frozen > 0.5 && base < 0.2);
}

// Vanilla's per-block gradient (h(x+1) - h(x-1), h(z+1) - h(z-1)) from the lattice neighbours
// (one surface evaluation each, run only when a rule asks). Unknown yet: `rule_block` is asked
// again once `main` has run the two neighbours (`P_STEEP_X`, `P_STEEP_Z`).
bool steep_needed = false;
bool column_steep(inout RuleColumn c) {
    if (c.steep < 0) {
        steep_needed = true;
        return false;
    }
    return c.steep == 1;
}

bool rule_test(uint at, inout RuleColumn c) {
    bool negate = false;
    for (int k = 0; k < 16 && rc(at) == C_NOT; k++) {
        negate = !negate;
        at = rc(at + 1u);
    }
    uint op = rc(at);
    bool r = false;
    const int stone_above = 1;
    if (op == C_BIOME) {
        uint words = rc(at + 1u);
        uint word = c.biome / 32u;
        r = word < words && ((rc(at + 2u + word) >> (c.biome % 32u)) & 1u) == 1u;
    } else if (op == C_NOISE) {
        float value = rule_noise[min(rc(at + 1u), 31u)];
        r = value >= uintBitsToFloat(rc(at + 2u)) && value <= uintBitsToFloat(rc(at + 3u));
    } else if (op == C_Y_ABOVE) {
        int y = c.y + (rc(at + 3u) != 0u ? stone_above : 0);
        r = y >= rci(at + 1u) + c.depth * rci(at + 2u);
    } else if (op == C_WATER) {
        r = c.water_height == INT_MIN
            || c.y + (rc(at + 3u) != 0u ? stone_above : 0) >= c.water_height + rci(at + 1u) + c.depth * rci(at + 2u);
    } else if (op == C_STONE_DEPTH) {
        int stone = rc(at + 4u) != 0u ? 64 : stone_above;
        int surface_add = rc(at + 2u) != 0u ? c.depth : 0;
        int range = rci(at + 3u);
        int secondary = range == 0 ? 0 : int((rule_noise[1] + 1.0) / 2.0 * float(range));
        r = stone <= 1 + rci(at + 1u) + surface_add + secondary;
    } else if (op == C_GRADIENT) {
        int low = rci(at + 1u), high = rci(at + 2u);
        if (c.y <= low) r = true;
        else if (c.y >= high) r = false;
        else r = column_random(c.x, c.z, 0x6AD1u) < 1.0 - float(c.y - low) / float(high - low);
    } else if (op == C_HOLE) {
        r = c.depth <= 0;
    } else if (op == C_STEEP) {
        r = column_steep(c);
    } else if (op == C_TEMPERATURE) {
        r = cold_enough(c.biome, c.y);
    } else if (op == C_ABOVE_PRELIMINARY) {
        r = c.y >= int(floor(c.preliminary)) + c.depth - 8;
    } else if (op == C_CONSTANT) {
        r = rc(at + 1u) != 0u;
    }
    return r != negate;
}

// The top block (an index into the program's rule blocks); the default block where no rule applies.
uint rule_block(inout RuleColumn c) {
    uint stack[32];
    int sp = 0;
    uint pc = 0u;
    for (int guard = 0; guard < 4096; guard++) {
        uint op = rc(pc);
        uint failed_end;
        if (op == R_BLOCK) return rc(pc + 1u);
        if (op == R_BANDS) {
            int offset = int(floor(rule_noise[2] * 4.0 + 0.5));
            int index = (c.y + offset + 192) % 192;
            if (index < 0) index += 192;
            return lut[rules_b.w + uint(index)];
        }
        if (op == R_SEQUENCE) {
            if (sp == 32) return rules_c.z;
            stack[sp] = rc(pc + 2u);
            sp++;
            pc += 3u;
            continue;
        }
        if (op == R_CONDITION) {
            if (rule_test(rc(pc + 1u), c)) {
                pc += 3u;
                continue;
            }
            failed_end = rc(pc + 2u);
        } else {
            failed_end = pc + 1u;
        }
        pc = failed_end;
        while (sp > 0 && pc == stack[sp - 1]) sp--;
        if (sp == 0) return rules_c.z;
    }
    return rules_c.z;
}

// The rule column at height `h` from the rule noise set `run` left in `v` (at
// (x, floor(h), z)): water height is the sea's for a floor under it.
RuleColumn rule_column(float h, uint biome, int x, int z, float limit, float preliminary) {
    uint n = min(rules_a.w, 32u);
    for (uint k = 0u; k < n; k++) rule_noise[k] = v[prog[rules_d.x + k] - rules_a.y];
    RuleColumn c;
    c.x = x; c.y = int(floor(h)); c.z = z;
    c.biome = biome;
    c.water_height = h < SEA_TOP ? int(rules_c.w) : INT_MIN;
    c.depth = int(float(rule_noise[0]) * 2.75 + 3.0 + column_random(x, z, 0x5EEDu) * 0.25);
    c.preliminary = preliminary;
    c.level = h;
    c.limit = limit;
    c.steep = -1;
    return c;
}

// The 8-byte ring sample of world sample (i, j): height | tag << 16, rgb | flags << 24
// (1 valid, 2 water, 8 canopy). Water cells keep their sea floor's height and kind (drawn under a
// translucent surface at y = 63) and carry the water's own colour (texture times biome tint, as
// the LOD's water quads), which the surface pass draws at vanilla's alpha.
// (block x, z; spacing step). Levels up to 128 blocks roll the canopy per cell: covered cells are
// leaves raised 5-8 blocks; coarser ones mix the leaves in by coverage.
// `freeze_top_layer` (vanilla's last decoration feature): snow on cold ground and leaves, ice
// on cold water. 1 = snow, 2 = ice, 0 = neither.
uint frost_at(float h, uint biome) {
    if (rules_a.x == 0u || rules_d.w == 0u) return 0u;
    if (h < SEA_TOP) return cold_enough(biome, int(rules_c.w) - 1) ? 2u : 0u;
    return cold_enough(biome, int(floor(h)) + 1) ? 1u : 0u;
}

uvec2 ring_cell(float h, uint biome, int i, int j, int x, int z, int step, uint rule_w, uint frost) {
    uint b = biome * 8u;
    uint flags = 1u;
    vec3 col;
    float height = h;
    if (frost == 2u) {
        // Ice: the sea's top block, drawn as land.
        uint ice = lut[rules_d.w + 1u];
        col = lut_rgb(ice);
        height = SEA_TOP;
        flags |= ((ice >> 24) & 15u) << 4;
    } else if (h < SEA_TOP) {
        col = lut_rgb(lut[b + 5u]);
        uint floor_w = rule_w != 0u ? rule_w : lut[b + (h < SEA_TOP - 12.0 ? 0u : 1u)];
        flags |= 2u | (((floor_w >> 24) & 15u) << 4);
    } else {
        uint ground = rule_w != 0u ? rule_w : lut[b + (h > 230.0 ? 4u : (h > 190.0 ? 3u : 2u))];
        if (frost == 1u) ground = lut[rules_d.w];
        col = lut_rgb(ground);
        uint kind = ground >> 24;
        uint leaves = lut[b + 6u];
        float cover = float(leaves >> 24) / 255.0;
        // The leaves' colour is their opaque texels' average: a crown in vanilla, with its gaps,
        // inner faces and AO, reads much darker. Crowns vary a little, as trees do (4-block patches).
        float crown = 0.6 + 0.16 * float(canopy_hash(x >> 2, z >> 2, 0xC40Bu) & 255u) / 255.0;
        vec3 leaf = lut_rgb(leaves) * crown;
        // Snow on the crowns where the canopy is cold (taller crowns reach colder air).
        if (rules_d.w != 0u && cold_enough(biome, int(floor(h)) + int((lut[b + 7u] >> 24) & 255u))) {
            leaf = mix(leaf, lut_rgb(lut[rules_d.w]), 0.75);
        }
        // Out to 4-block cells the real trees stand on the ground (`tree_lod`, vanilla's own
        // trees); farther out the canopy only tints the ground by its cover (raised cells
        // there were blobs nothing like the trees).
        if (cover > 0.0 && step > 4) {
            col = mix(col, leaf, cover);
            flags |= 8u;
        }
        // Bits 4..7 of the flags byte: the surface kind (far_ring_gpu::TEXTURE tiles).
        flags |= (kind & 15u) << 4;
    }
    uint hq = uint(clamp(round((height + 128.0) * 8.0), 0.0, 65535.0));
    uint tag = (uint(i) & 255u) | ((uint(j) & 255u) << 8);
    return uvec2(hq | (tag << 16), pack_rgb(col) | (flags << 24));
}

// One sample's evaluations, each the program over one node set at one position. All of them go
// through the one call of `run` below: every call site is a whole inlined copy of the
// interpreter for the driver to compile, and with ten of them (the surface, four cell
// sub-samples, the climate, the rules twice with two steepness neighbours each) a cold
// shader cache took 36 s to build the pipeline at startup.
const int P_SURFACE = 0;
const int P_CLIMATE = 5, P_RULES = 6, P_STEEP_X = 7, P_STEEP_Z = 8, P_DONE = 9;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= zoom.w) return;
    uint index = zoom.z + i;
    int side = grid.w;
    int x = grid.x + int(index % uint(side)) * grid.z;
    int z = grid.y + int(index / uint(side)) * grid.z;
    float limit = band.x;
    // A ring cell of 16 blocks or more stands for all the ground it covers, not the one point at
    // its centre: water or land by the majority of its four corners (ties keep the centre's), at
    // the mean height of that majority. Point samples put a narrow river in or out of a coarse
    // cell by chance, so it jumped sideways, broke up or vanished from one level to the next.
    float wet = 0.0, dry = 0.0, nwet = 0.0, ndry = 0.0;
    float level = 0.0, preliminary = 0.0, hx = 0.0;
    uint biome = 0xFFFFu;
    uint rule_w = 0u;
    bool ruled = false;
    RuleColumn c;
    c.steep = -1;
    int phase = P_SURFACE;
    for (int guard = 0; guard < 16 && phase != P_DONE; guard++) {
        uint s0 = surface.x, s1 = surface.y;
        ivec3 pos = ivec3(x, 0, z);
        if (phase == P_CLIMATE) {
            int y = clamp(int(floor(level)), int(roots_b.z), int(roots_b.w));
            s0 = climate.x; s1 = climate.y;
            pos = quart_at_block(ivec3(x, y, z)) << 2;
        } else if (phase == P_RULES) {
            s0 = rules_a.y; s1 = rules_a.z;
            pos = ivec3(x, int(floor(level)), z);
        } else if (phase == P_STEEP_X) {
            pos = ivec3(x + max(int(rules_d.y), 1), 0, z);
        } else if (phase == P_STEEP_Z) {
            pos = ivec3(x, 0, z + max(int(rules_d.z), 1));
        }
        run(s0, s1, pos, limit);
        int next = P_DONE;
        bool try_rules = false;
        if (phase == P_SURFACE) {
            level = surface_from_v();
            if (ring.x == 2) {
                outv[index] = floatBitsToUint(level);
                return;
            }
            // The preliminary surface (a node of the same lattice corner) before `v` is reused.
            preliminary = rules_a.x != 0u ? v[rules_b.x - surface.x] + uintBitsToFloat(rules_b.y) : 0.0;
            bool finite = !isnan(level) && !isinf(level);
            // Exact tops: the block above the column's highest `final_density > 0`, searched
            // from 32 blocks over the far surface (export_eval.rs `exact_top`).
            if (finite && exact_b.w != 0u) {
                int top = exact_top(x, z, clamp(int(floor(level)) + 32, int(roots_b.z), int(roots_b.w)));
                finite = top != EXACT_NONE;
                level = finite ? float(top) : nan_value();
                // Debug (`DS_EXACT_TOPS=2`): slot 0's lattice value at the corner under the top
                // and that corner's Y, for `far_gen_gpu::verify_eps` (no height or biome).
                if (exact_b.w == 2u) {
                    ivec3 cell = exact_cell();
                    int y0 = finite ? top - 1 : int(roots_b.z);
                    y0 -= rem_euclid(y0, cell.y);
                    run(exact_a.x, exact_a.y, ivec3(x - rem_euclid(x, cell.x), y0, z - rem_euclid(z, cell.z)), 0.0);
                    outv[index * 2u] = floatBitsToUint(v[exact_c.x - exact_a.x]);
                    outv[index * 2u + 1u] = uint(y0);
                    return;
                }
            }
            next = !finite ? P_DONE : P_CLIMATE;
            // Cells of 2-8 blocks are point samples, the column at their own position, so a
            // sample never changes when a finer level replaces it (exact near LOD, D5); at 4 and 8
            // blocks the sub-samples also missed the lattice the corner-only path assumes (D4).
            // Coarser cells take their four corners, each evaluated once by the job's corner pass
            // and shared by the four cells around it (five evaluations a cell were most of the fill).
            if (finite && ring.x == 1 && grid.z >= 16) {
                uint a = index % uint(side), b = index / uint(side), cw = uint(side) + 1u;
                for (uint n = 0u; n < 4u; n++) {
                    float h = corners[surface.w + (b + (n >> 1u)) * cw + a + (n & 1u)];
                    if (!isnan(h) && !isinf(h)) {
                        if (h < SEA_TOP) { wet += h; nwet += 1.0; } else { dry += h; ndry += 1.0; }
                    }
                }
                bool water = nwet == ndry ? level < SEA_TOP : nwet > ndry;
                if (water && nwet > 0.0) level = wet / nwet;
                else if (!water && ndry > 0.0) level = dry / ndry;
            }
        } else if (phase == P_CLIMATE) {
            biome = biome_from_climate();
            next = rules_a.x != 0u && biome != 0xFFFFu ? P_RULES : P_DONE;
        } else if (phase == P_RULES) {
            c = rule_column(level, biome, x, z, limit, preliminary);
            try_rules = true;
        } else if (phase == P_STEEP_X) {
            hx = surface_from_v();
            next = P_STEEP_Z;
        } else {
            float hz = surface_from_v();
            int cx = max(int(rules_d.y), 1), cz = max(int(rules_d.z), 1);
            float gx = (hx - c.level) * 2.0 / float(cx);
            float gz = (hz - c.level) * 2.0 / float(cz);
            c.steep = (gx <= -4.0 || gz >= 4.0) ? 1 : 0;
            try_rules = true;
        }
        if (next == P_CLIMATE && ring.w == 1) {
            biome = 0u; // debug: no biome lookup
            next = rules_a.x != 0u ? P_RULES : P_DONE;
        }
        if (try_rules) {
            steep_needed = false;
            uint block = rule_block(c);
            if (steep_needed && c.steep < 0) {
                next = P_STEEP_X;
            } else {
                last_rule_block = block;
                rule_w = lut[rules_b.z + block * rules_c.y + biome];
                ruled = true;
            }
        }
        phase = next;
    }
    bool ok = biome != 0xFFFFu && !isnan(level) && !isinf(level);
    if (ring.x == 1) {
        int si = ring.y + int(index % uint(side));
        int sj = ring.z + int(index / uint(side));
        uint slot = uint(rem_euclid(sj, RING_SIDE) * RING_SIDE + rem_euclid(si, RING_SIDE));
        if (!ok || !ruled) rule_w = 0u;
        if (ring.w == 3 && rule_w != 0u) rule_w = 0xFF00FFu | (rule_w & 0xFF000000u); // debug: rule cells
        uvec2 w = ok ? ring_cell(level, biome, si, sj, x, z, grid.z, rule_w, frost_at(level, biome)) : uvec2(0u);
        if (ring.w == 4 && ok) {
            // debug: each level its own hue (spacing 1, 2, 4, ... blocks).
            const uint hues[6] = uint[6](0x0000FFu, 0x00FF00u, 0xFF0000u, 0x00FFFFu, 0xFF00FFu, 0xFFFF00u);
            uint lvl = uint(findMSB(uint(grid.z)));
            vec3 tint = lut_rgb(hues[lvl % 6u]);
            w.y = (w.y & 0xFF000000u) | pack_rgb(mix(lut_rgb(w.y), tint, 0.6));
        }
        outv[slot * 2u] = w.x;
        outv[slot * 2u + 1u] = w.y;
        return;
    }
    // The readback's biome word carries the rule block + 1 in its high half (0: none).
    uint block_w = 0u;
    if (ruled && ok) {
        uint frost = frost_at(level, biome);
        // 0xFFFF: snow on top, 0xFFFE: ice over the water (`far_gen_gpu::raw_from_words`).
        block_w = (frost == 1u ? 0xFFFFu : (frost == 2u ? 0xFFFEu : last_rule_block + 1u)) << 16;
    }
    outv[index * 2u] = floatBitsToUint(level);
    outv[index * 2u + 1u] = biome | block_w;
}
