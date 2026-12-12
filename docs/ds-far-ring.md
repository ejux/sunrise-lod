# Distant Sunrises: far terrain (the far ring)

Past the LOD, DS draws a light heightmap of the world's seed out to a set distance, at most the
world border. It is drawn from the noise router alone, so no chunk is ever generated for it. From
altitude the whole seed is visible: continents, mountain ranges, forests, deserts, snow and
oceans, fading into a sky-coloured height fog. Code: `src/far_ring.rs` (sampling, tiles, cache,
colours), `src/far_ring_gpu.rs` (GPU rings, mesh, draws), `shaders/core/ds_far_ring.vsh/fsh` and
`shaders/include/far_fog.glsl`.

## Design

**Clipmap.** There are 13 nested levels of 511 x 511 height samples. Level `k` is spaced
`32 << k` blocks apart, from 32 blocks up to 131,072. Each level is centred on the camera, snapped
to an even sample, and reaches `255 * spacing` blocks: 8,160 at level 0 and 33.4M at level 12,
which is past the border. Each level's centre is cut out where the next finer level draws: its
hole is the finer window, shrunk by one finer sample so the two overlap. That leaves no cracks;
the finer level sits on top, and the overlap is lost in the fog at the distances involved.

**Samples.** Heights are the noise router's 2D `chunk_surface_level` (`preliminary_surface_level`).
Biomes come from the noise biome source at that height. Both come through the new engine call
`DetachedChunkGenerator::sample_surface_grid(origin, step, side, band_limit)`, which skips 3D
density, surface rules and carvers. From 128-block spacing up, it samples band-limited noise:
`sunrise_core::density::with_band_limit` fades out each octave finer than half the grid's
frequency, instead of aliasing it into speckle. A superflat or mod-terrain level returns
`Unavailable`, and the far ring then draws nothing.

Samples are fetched in world-aligned 32 x 32 tiles on two below-normal-priority threads. The
finest active level is filled first, nearest tiles first. Tiles straddling the world border are
sampled point by point; points past the border stay empty.

**Disk cache.** Each tile is cached as
`<world>/data/distantsunrises/far_ring/<seed>/<dimension>/<level>/<tx>_<tz>.bin`. The format is
"DSFR", a version byte, the biome palette, then 1,024 x (f32 height, u16 biome). That is about
6.2 KB a tile. Colours are applied after loading, so the cache stays valid when colours change.

**Colours** come from DS's existing tables:
- Ground: the top block a biome's surface rules usually paint (`surface_block`: grass, sand, red
  sand, snow, stone, gravel, mycelium, mud; stone above y=190 and snow above y=230 for generic
  biomes), coloured by `block_color` with the biome tint.
- Forests: the stand-in canopy of `canopy.rs`. On the three finest levels (32, 64 and 128 blocks)
  the `canopy_run` roll decides which samples are leaves. Those take the leaves colour and are
  raised 5-8 blocks, as the 2D canopy does in the LOD. Coarser levels blend the leaves colour by
  canopy coverage, without a raise.
- Water: below y=63, a sample is flat water at y=63, with `water_surface_color` mixed toward the
  floor's colour in shallows and toward deep blue with depth. It is flagged as water: unlit, with
  a sky sheen at grazing angles.

**Real LOD overwrites the estimate.** On levels 0-3, a tile's samples are replaced by the real
d5 (level 0) or d6 (levels 1-3) LOD column under them wherever one exists. `tick_server_dimension`
passes every section that `propagate_up` touched to `far_ring::note_lod_sections`, so held tiles
pick up new real columns as the world is explored.

**GPU.** Each level is one storage buffer of 511 x 511 x 8 bytes (about 2.09 MB), used as a
toroidal ring: world sample `(i, j)` lives in slot `(i mod 511, j mod 511)`.
- Word 0 is the height (`(h + 128) * 8`, 16 bits) plus a 16-bit tag (the low byte of `i` and of
  `j`).
- Word 1 is RGB plus flags (valid, water, real, canopy).

When the window moves, only the rows it enters are rewritten, or every row if it moved along X. A
slot whose tag doesn't match the window is stale, and its triangles are discarded until the
upload lands. Up to 384 rows (1.5 MB) are uploaded per frame.

One shared index buffer (510 x 510 cells, 1.56M indices, 6.2 MB) is drawn once per active level,
with the vertex shader pulling samples by `gl_VertexIndex`. The central 252 x 252 cells, always
inside a finer level's hole, come last in the index buffer. A level with a finer level active
stops before them, and the fragment shader cuts the rest of the hole.

**Depth.** Positions are camera-relative, computed in f64 on the CPU (window origin minus
camera) before the f32 offset, so there is no jitter at 30M. Depth is DS's reversed Z with an
infinite far plane (`clip.z = near`, so depth = near / w) on the engine's Depth32Float. The
ring sits one block lower than its height, so the real LOD wins wherever both draw.

**Seam with the LOD.** The LOD dithers out (Bayer 4x4) over the last 12% of its reach, and the
far ring dithers in from 80% to 92% of it. While the far ring is on, the LOD quads use the far
ring's height fog instead of their horizon fade. The LOD's QuadParams `fog_and_clip.w` carries
`-reach` in this mode, so there is no fog band at the LOD's edge.

**Levels switch off with altitude.** Level `k` stops drawing once the camera is
`0.5 * 255 * spacing` above sea level: 4,080 blocks for level 0, 8,160 for level 1, and so on.
From there its whole window is under the camera, and the next level is fine enough. A level
starts filling its hole when the camera passes 60% of that height, so the hole is ready when the
finer level goes. The coarsest level in use never switches off.

**Shading.**
- Normals come from the four neighbours.
- Sun: soft (wrapped) sunlight, relative to flat ground so flat land matches the LOD's top faces,
  with the sun direction from the level's day time (vanilla's celestial angle).
- Sky light: `0.75 + 0.25 n.y`.
- Cavity AO: how far the ring two samples out rises above the sample.
- Lightmap: the sky-15 texel, so night and storms darken the far ring with the rest.

**Fog.** Exponential height fog: density `a * exp(-b (y - 63))`, integrated exactly along the
ray, with a = 1/45,000 per block and b = 1/400. The scattered light is the vanilla fog colour,
which is the sky's colour at the horizon. Towards the sun it warms by
`pow(dot(view, sun), 6)`. Low ground thickens into haze and peaks stand out of it, with no flat
band at the horizon.

**Curvature** (optional): the ground drops by `d^2 / (2R)` with R = 2,000,000 blocks, so the
horizon bends from very high up.

## Settings

| Key | Options | Default |
| --- | --- | --- |
| `far_terrain_distance` | off, 65,536, 262,144, 1,048,576, 4,194,304, world border | 262,144 (7 levels) |
| `far_terrain_curvature` | on / off | off |

The structure is open-ended. A level count follows from the distance (`level_count`), and
`LEVELS`, `SIDE` and `BASE_SHIFT` are constants: a further level or finer base spacing is a
constant change plus memory.

## Memory and sampling

Per level (from the `far_ring_budget` test; ring = the window less the finer level's hole):

| Level | Spacing | Reach (blocks) | Tiles | Samples | CPU tiles | GPU ring |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 32 | 8,160 | 256 | 262,144 | 2.0 MiB | 1.99 MiB |
| 1-12 (each) | 64 to 131,072 | 16,320 to 33.4M | 207 | 211,968 | 1.6 MiB | 1.99 MiB |

Totals:

| | Levels | Samples to fill | CPU tiles | GPU rings | Index mesh | Disk cache (one view) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default (262,144) | 7 | 1.53M | 11.7 MiB | 13.9 MiB | 6.0 MiB | about 9.3 MB |
| World border | 13 | 2.81M | 21.4 MiB | 25.9 MiB | 6.0 MiB | about 17 MB |

Each `Sample` is 8 bytes on the CPU (f32 height, packed RGB and flags). The disk cache holds only
the raw height and biome.

**Sampling rate.** When the camera moves at `v` blocks a second, level `k` enters a new row
every `s_k` blocks. That costs about `511 v / s_k` samples a second, or `511 v * 2/32 ≈ 32 v` in
all, since the spacings sum to twice the finest. Rows come in pairs, as the centre snaps to even
samples, and in practice whole 32-sample tiles. So:
- flying with an elytra (about 30 b/s) needs about 1,000 samples a second;
- creative sprint-flying (about 22 b/s) about 700;
- a 1,000 b/s teleport-like sweep about 32,000.

A first fill is 1.53M samples at the default, or 2.81M at the border, and is read back from disk
on later visits. Each sample is one 2D noise-router evaluation and one biome lookup. The
`ds status` line reports `far_sampled` and `far_ms`, plus per-level `far_levels=k:held/needed:ms`.
Those give the real per-sample cost on a machine, so no timing figures are quoted here: timing
benchmarks are paused.

## Shots

Taken from the test world with `tools/ds_shots.py --view name:y:pitch`, saved to
`run/ds-shots/far-terrain/`. Good ones are copied to `run/shots/2026-12-11/farring-*.png`. See the
final hand-off for which ones exist.

## Untested and open

- **Shader packs.** With a pack active, the far ring is not drawn and the LOD keeps its old fog.
  The plan is to route levels within 262,144 blocks through the pack's `dh_terrain`/`dh_water`
  programs, with a pack-free layer past that. It needs the DH vertex-format path
  (`shader_pack.rs`) to accept a pulled heightmap, and isn't done.
- **Mod terrain and superflat.** Mod terrain gets `Unavailable`, so nothing is drawn. Superflat
  is untested.
- **Nether and End.** The surface level means little under the Nether's roof, and the End is
  mostly void. Nothing restricts the far ring to the overworld yet.
- **Biome colour at coarse levels.** One biome per sample; a coarse sample can land on a river
  and paint a whole 4-km cell with river colour. A mode-of-neighbourhood biome would be steadier.
- **Fog constants.** These were tuned by eye on a few shots; see the shot notes in the hand-off.
- **Dedicated servers.** The generator comes from the integrated server. On a remote server
  there is no generator, and the far ring stays empty.
- **Sampling cost.** Not timed (benchmarks paused); `ds status` reports it.

## Coarse-first fill and the tp timing test (2026-12-11, ds-far-ring)

Tile order is now coarsest level first, nearest tile first within a level. Workers are all
cores minus two (14 here, clamp 2..14). A level's fetch hole (and the draw hole) is only cut once
the finer level holds every tile it needs, so a coarse level covers the hole until then. The
ring no longer fades out inside the LOD's reach: it sits one block under the real LOD, which wins
by depth, and shows through wherever the LOD has not filled (after a teleport).

`tools/ds_far_fill.py` (wait for the spawn fill, `tp @s 100000 300 0`, hold at y=300, poll
`ds status` or shoot at fixed delays). Desktop (i9-11900K, 14 workers, RTX 3070), seed 1234,
runs `ff-A3` (timing, polls) and `ff-C1` (shots in `run/ds-shots/ff-C1/shots/`):

| Seconds after the tp call returns | Held |
| ---: | --- |
| 0 | levels 5, 6 mostly in |
| about 4 | levels 5, 6 full; sky hole gone since the fix (`ff-C1/tp004s.png`) |
| about 7 | levels 4-6 full |
| about 13 | levels 2-6 full |
| about 18 | level 1 full; level 0 starts |
| about 32 | all 1,652 tiles: sharp |

Shot at 1.8 s already shows the whole horizon (coarse). CPU cost per level (ms of sampling,
summed over threads, run `ff-A3`): L0 353,959, L1 126,914, L2 97,131, L3 81,481, L4 68,064,
L5 65,057, L6 74,949. Level 0 alone is a third of all CPU time: 0.7 s a tile, 175 us a sample.
CPU before (helper's first build, 1x1 sampling, 2 threads): 1.53M samples, 41.9 s summed
sampling. CPU after (2x2 sub-samples, 14 threads): 6.77M sub-samples, about 32 s wall, about
800 s summed. The GPU fill is next.

## GPU tile generation (2026-12-11, ds-far-ring)

`DS_FAR_GEN=cpu|gpu|auto` (default auto: GPU when the generator exports a program and compute is
available, CPU otherwise or on any failure). `DS_FAR_GEN_TILES` caps tiles per frame (default 24);
`DS_FAR_GEN_VERIFY=1` re-samples every GPU tile on the CPU and prints
`parity=<level>:<samples>/<height misses>/<biome misses>` in `ds status`.

**What runs on the GPU.** `sample_tile` first asks `far_gen_gpu::sample`. The sampling thread
queues a request (origin, step, band flag) and blocks (8 s timeout, then CPU). Each frame the
render thread, in a compute pass, dispatches as many queued tiles as the pacing allows
(`ds_far_gen.csh`, 4,096 threads per tile), keeps up to 48 output slots in flight, polls the
read-back tickets, and answers the thread with a `RawTile` built like the CPU's, so colouring,
the disk cache and uploads are unchanged. The shader evaluates the flattened density graph:
surface level (find-top-surface search from the upper bound down in 8-block steps, clamped), then
the biome (BiomeZoom jitter with 64-bit LCG emulation, six climate fields at the quart position,
linear multi-noise search over 7,594 entries, strict-minimum tie-break). Band limiting follows the
CPU: octave weight `clamp(2 - f/M, 0, 1)` on levels at 128-block spacing and up.

**Not ported / limits.** Only the plain overworld (multi-noise biome source, vanilla noise
router). Superflat, mod terrain, mod biome regions and any sampler the exporter does not know
(it reports the type) fall back to the CPU. The GPU path matches the CPU on 16-block lattice
positions only (the ring's); unaligned positions would not be band-limited the same way (the CPU
band-limits only pointwise samples). No f64 on the GPU, so noise uses fixed-point coordinates and
f32 elsewhere (differences of about 1e-6 in climate values, rare biome border flips).

**Parity** (mirror, `cargo test -p sunrise-world --lib gpu_ -- --ignored` with
`SUNRISE_TEST_RESOURCES`): 0/3,328 height misses, 1/3,328 biome misses; climate fields agree to
4e-6. In game on the GPU kernel itself (12.7M samples over levels 0-6): height misses 132 of 2.30M
(level 0) to 5 of 1.16M (level 6); biome misses 0.05% (level 0) to 0.016% (level 6).

**Timings** (y=300 after `/tp`, 1,652 tiles, 14-thread CPU vs RTX 3070): coarse view 6.1 s CPU,
3.0 s GPU; all tiles 30.3 s CPU, 9.6 s GPU. 1% low 29 vs 25 fps, p99 17.3 vs 20.0 ms.
See `docs/ds-log.md` (2026-12-11 afternoon).
