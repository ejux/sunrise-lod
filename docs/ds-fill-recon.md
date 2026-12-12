# Distant Sunrises: why full-detail fill falls behind in flight (recon, 2026-12-09)

**The question.** Flying at 16 blocks/s, DS adds 4.3 chunk columns/s of full-detail terrain
against the old LOD's 56. It covers only half the ground at the far end (28.3k vs 55.8k chunk
columns), and it hasn't recovered after flying back and waiting 30 s.

**The answer, in short.** The terrain data arrives fast enough. It then waits to be meshed.

- The ingest actor hands the meshers at most 16 sections per client tick, which is 320
  sections/s.
- The queue of sections waiting for a mesh has no bound. It holds 8k-16k sections in flight, and
  16k when the hold starts, which is 25-50 s of work at that rate.
- That queue is served nearest 64-block band first, coarsest first within a band. Each new
  detail-0 section also queues its neighbours and its coarser ancestors for a re-mesh. So
  full-detail sections ahead of the player, and coarse sections far away, wait behind a stream
  of nearer re-meshes.
- On the generation side, one rule starves coarse generation while flying: when detail-0
  dispatch is paused, the whole tick's dispatch loop stops.

"Doesn't recover" is a backlog, not lost data. The sections are in memory or on disk, and are
adopted at 114/s on the way back, but they sit in the mesh queue.

## How this was found

1. Seven read-only subagents (no edits, no builds), whose claims I checked in the code (the
   corrections are noted below):
   - five Sonnet agents, one per stage: planner, generation, ingest, meshing and upload,
     eviction and the kept cache;
   - one Sonnet agent on the old LOD;
   - one Haiku agent for the constants sweep.
2. One bench with count-only counters (run `recon`, 3840x2160; resolution doesn't matter here).
   Per frame interval, the counters record:
   - jobs enqueued and finished per detail;
   - ticks skipped for lack of server time, and picks that came back empty;
   - chunks entering the octree, by source;
   - uploads and retirements per detail;
   - evictions, bring-backs and disk adoptions;
   - terminal marks.

   Gauges record generation jobs in flight, the mesher queue, the mesh dirty queue, the kept
   cache and the ingest queue. They are the `gen_*`, `oct_*`, `up_*`, `retire_*`, `evict_*` and
   `g_*` columns of `run/ds-bench/recon/ds-frames.csv` (`src/frame_log.rs`, `Ctr` and `Gauge`).

**Units.** "Detail" means two different things in DS:

| | Planner and generation (`lod.rs`) | Octree, meshing and GPU (`octree.rs`) |
|---|---|---|
| Section size | 64 blocks (`lod.rs:7`) | 32 blocks (`octree.rs:24`) |
| Detail levels | 0..6 | 0..4 (`octree.rs:28`) |
| One detail-0 section covers | 16 chunk columns | 4 chunk columns, per 32-block vertical slice |

Detail 0 means 1-block cells in both.

## Pipeline map

Per-second figures are means over the phase in `recon`. "out" is the outbound flight, "back" the
return, "hold" the 30 s wait.

### 1. Planner (`lib.rs`, `lod.rs`)

**Desired leaves.**
- The quadtree splits a node while it's within the split distance (`lod.rs:900-946`):
  `12*16*2^d` blocks at Medium quality (`config.rs:205-218`).
- The detail-1 split is floored at `(vanilla_rd+12)*16` = 384 blocks. So detail 0 exists within
  384 blocks (24 chunks) of the camera, and the planner keeps about 2,700 full-detail chunk
  columns.
- The radius is 128 chunks (2,048 blocks, `config.rs:175`).

**Order** (`lod.rs:813-894`):
- First the Seam band: detail-0 leaves in the ring from 64 blocks inside to 128 blocks outside
  the vanilla edge.
- Then Backdrop: detail ≥2, coarsest first.
- Then Rest: everything else at detail 0 or 1.
- Within a band, by `chebyshev/(detail+6)`.

**Rebuild.**
- It happens after 64 blocks of movement (`lib.rs:1135-1151`), about every 4 s in flight.
- All three cursors reset to 0 (`lib.rs:1188-1198`).
- An in-flight leaf pins `sample_cursor`, so covered leaves behind it are re-scanned
  (`lib.rs:1283-1318`).

**Limit.** Up to 4 enqueues per tick while the near chunks are loading (`lib.rs:1421-1431`),
otherwise unlimited. That allows 1,280 chunk columns/s, so it doesn't bind.

**Measured.** The pick came back empty with part of the list hidden by the disk-probe cursor
almost never (`pick_gated_by_disk` 0-0.1/s). The disk-probe gate is not the cause.

### 2. Generation (`gen_worker.rs`)

**The pool.**
- `ceil(cores/2) - meshing_threads(cores)` workers (`gen_worker.rs:131-137`). That is 5 at 16
  logical cores.
- It is a FIFO: `enqueue` pushes onto a `VecDeque` (`gen_worker.rs:290-350`), workers pop the
  front (`gen_worker.rs:599`).
- Its cap is 20 jobs per worker (`gen_worker.rs:30`).

**One job** is one planner section:
- Detail 0: real `generate_chunk(Features)` for each of its 16 chunks, serially
  (`gen_worker.rs:645-659`, `config.rs:178`).
- Coarser: one approximate noise grid (`gen_worker.rs:693-697`).

**Detail-0 backpressure.** `detail0_paused` (`gen_worker.rs:40-42, 250-275`) holds new detail-0
jobs while 2 per worker are unfinished, or while 64 chunk snapshots are buffered.

**Head-of-line block (verified).**
- While detail 0 is paused, `enqueue` returns false (`gen_worker.rs:306-308`).
- The dispatch loop then `break`s (`lib.rs:1552-1554`). Every leaf behind it waits a tick,
  coarse ones included.
- Seam detail-0 leaves sort first, so in flight they hold the gate shut most ticks.

**Cancellation.** A replan drops only queued jobs (`gen_worker.rs:417-427`). Running jobs finish.
Epochs only change on dimension unload or world close. So flying doesn't waste generation work.

**Measured.**

| | out | back | hold |
|---|---|---|---|
| Detail-0 jobs (16 chunks each) per s | 4.1 | 1.6 | 0.1 |
| Coarse jobs per s | 0.9 | 9.6 | 17.9 |
| Generation jobs in flight (of a cap of 100) | 14 mean | 42 | 28 |
| Ticks skipped by `server_has_time()` per s | 3.2 (16 % of ticks) | 1.4 | 0.1 |

Coarse generation nearly stops in flight, which is the head-of-line block.

### 3. Results, backlog and ingest (`lib.rs`, `pipeline.rs`, `octree_ingest.rs`)

**Two stores.**
- The octree store is what reaches the GPU. Every chunk source feeds it first, through
  `pipeline::ingest_chunk` / `ingest_chunks_batch` (`lib.rs:909-911, 1577-1581, 1599`).
- The legacy 2D column store and its 512-chunk backlog are a side path
  (`lib.rs:919, 1584, 1604`). They are not on the critical path for GPU sections, and they
  throttle nothing upstream.

**Ingest actor.**
- One thread (`pipeline.rs:953-955`).
- Each loop: 32 chunks, 16 distant grids, 1 evict pass, 1 mesh dispatch
  (`pipeline.rs:1201-1205`).
- Its queue is unbounded and has no backpressure.
- It drops queued chunks outside the detail-0 eviction radius (`pipeline.rs:817-833`). Measured
  `oct_dropped` was 0.1-3.8/s, which is negligible.

**Measured: chunks entering the octree per second.**

| | out | back | hold |
|---|---|---|---|
| Loaded (vanilla) | 74 | 51 | 20 |
| Saved (disk) | 23 | 3 | 0 |
| Generated | 41 | 19 | 0.5 |
| **Total** | **138** | | |

In flight, 138 chunks/s go in. Keeping the full-detail ring full at 16 blocks/s needs about 48.
The ingest queue averaged 30 (max 146). **Supply is about 3x what's needed. This stage is not
the bottleneck.**

### 4. Meshing and upload (`pipeline.rs`, `mesh.rs`, `render_bridge.rs`)

**Queueing.**
- `Pipeline::queue` puts every touched section on an unbounded dirty `VecDeque` (`pipeline.rs:505`).
- For each new section it also queues up to 6 face neighbours that are already meshed
  (`pipeline.rs:1958-1965` region), plus the ancestors that propagation marks dirty.

**Dispatch (verified).**
- `dispatch_meshes_for_camera` runs once per mesh request: one per client tick, coalesced per
  dimension (`pipeline.rs:2514-2527`).
- Each run partially sorts the whole dirty queue and takes `MESHES_PER_TICK` = 16
  (`pipeline.rs:39, 2017-2038`), capped by 64 pending jobs (`pipeline.rs:41`).
- That makes **at most 320 sections/s**, and fewer when the actor is busy ingesting.
- Order: nearest 64-block band, coarsest first within the band (`pipeline.rs:259-290`).

**Mesher threads.** `meshing_threads(16) = 3` (`pipeline.rs:254-257`).

**Upload.** It drains everything each tick in at most 0.87 ms (measured earlier). It doesn't
bind.

**Single player** has no server-to-client sync step: octree sync is remote-only
(`lib.rs:542-551`).

**Measured.**

| | out | back | hold |
|---|---|---|---|
| Mesh dirty queue, sections (mean / max) | 7,914 / 15,697 | 16,131 / 18,658 | 15,878 / 18,581 |
| Mesher worker queue (mean / max, of 64) | 0 / 13 | 4 / 25 | 7 / 13 |
| Detail-0 uploads per s | 21 | 113 | 147 |
| Coarse uploads per s | 83 | 118 | 51 |

- **Dispatch is pinned at the cap.** During the hold, mesh-produced uploads plus retirements
  total exactly 320/s.
- **The meshers sit idle.** Their queue is almost always below 25 of 64.
- **Dispatch is the bottleneck**, not mesher CPU, ingest or upload.
- **Coarse re-meshes crowd out detail 0.** In flight, coarse uploads (83/s) outnumber detail-0
  uploads (21/s) four to one, because each new detail-0 section re-dirties its ancestors and
  neighbours.

### 5. Eviction and the kept cache (`pipeline.rs`, `octree_ingest.rs`, `kept.rs`)

**Eviction.**
- Each detail has an active radius: the split rings (`lib.rs:356-366`).
- Sections beyond `radius * 20/19 + 128` blocks are evicted, at most 64 per pass
  (`pipeline.rs:664-667, 1203`; `octree_ingest.rs:396-459`). For detail 0 that is 532 blocks.
- An evicted section is RLE-compressed into the kept cache, its coverage proof is removed (so it
  can be regenerated or reloaded), its GPU copy is retired with an empty section, and it's
  removed from `REQUESTED_DISK`.

**Kept cache.**
- Budget `512 MiB * rd/512`, which is 128 MiB at 128 chunks. Over budget it trims the finest
  detail first (`kept.rs:67-71, 141-155`).
- Bring-back: 16 per pass, coarsest level first, only while the mesher queue is ≤ 32
  (`pipeline.rs:1518-1538`).

**Measured.**

| | out | back | hold |
|---|---|---|---|
| Detail-0 sections evicted per s | 116 | 117 | 0 |
| Coarse sections evicted per s | 48 | 52 | 3.4 |
| Brought back from the kept cache per s | 0 | 48 | 0 |
| Adopted from disk per s | 24 | 114 | 11 |
| Kept cache, sections | | | 18,216, static |

- `bring_back_blocked` was 0, because the mesher queue never passes 32.
- `terminal_marked` was 0.
- The kept sections are the flight path's. Spawn's own sections came back from the kept cache
  and from disk on the return. They then joined the dirty mesh queue.

## Throughput model, flying out

| Stage | Capacity | Measured | Needed (ring of 48 chunk columns/s) |
|---|---|---|---|
| Planner picks | ~1,280 chunk columns/s | n/a | ≥48 |
| Detail-0 generation | 5 workers / `generate_chunk` time | 41 chunks/s | together with loaded chunks |
| Chunks into the octree (all sources) | 32 per actor loop | **138 chunks/s** | ≥48 ✔ |
| Ingest actor queue | unbounded | 30 mean | ✔ |
| **Mesh dispatch** | **16 per client tick = 320 sections/s, shared by all details and re-meshes** | 111/s produced (the actor is busy ingesting), of which **21/s detail 0** | each 32-block column needs several vertical sections plus neighbour and ancestor re-meshes ✘ |
| Mesher threads (3) | not measured; queue mostly empty | idle | ✔ (headroom unknown) |
| Upload | ≤0.87 ms per pass, drains everything | 104 non-empty/s | ✔ |
| Eviction behind | 64 per pass | 116 detail 0/s | removes the trailing edge of the ring |

**Bottleneck: mesh dispatch.** Supply is 3x what's needed, but only about 21 detail-0 sections/s
reach the GPU, which works out to about 4 chunk columns/s of new full detail. Meanwhile 116
detail-0 sections/s are evicted behind. So the ring shrinks to about 220 chunk columns at the far
end.

## Why it doesn't recover after waiting

1. **The flight leaves a dirty mesh queue of 15-18k sections.** It includes everything adopted
   from disk and brought back on the return (114 + 48 sections/s). At the 320/s dispatch cap that
   is 50-60 s of work. A 30 s hold can't drain it, and coarse generation keeps adding to it
   (18 jobs/s in the hold, each dirtying several sections).
2. **Far coarse sections are served last.** The order is nearest 64-block band first, coarsest
   first within a band. So the horizon at 1-2 km is dispatched only once nothing nearer is dirty.
   Any-detail coverage stays at exactly 28,288 for the whole return flight: not one horizon
   section reaches the GPU in 125 s. It starts to climb only in the hold (30,016 after 30 s).
3. **Coarse generation in flight is near zero** (0.9 jobs/s, the head-of-line block). So the
   coarse ring ahead of the player was never generated. At the far end the horizon is half
   missing, which is the 28k.

**Not a bug of the "data lost" kind.** Nothing was marked terminal. The disk-probe gate and
bring-back throttling didn't block anything. Dropped chunks were negligible. The data exists and
waits in line. **It would be a bug in effect**: with continuous flight the horizon never catches
up, and the queue grows without bound.

## Ranked causes, with evidence and proposed fixes

| # | Cause | Evidence | Proposed fix | Expected gain |
|---|---|---|---|---|
| 1 | Mesh dispatch capped at 16 sections per client tick, on the ingest actor, one dispatch per tick | Dirty queue 8-18k; mesher queue ≤25 of 64; hold uploads exactly 320/s; `pipeline.rs:39, 2032-2038` | Top up the mesher queue to `MAX_PENDING_MESH_JOBS` on every dispatch (and on every actor loop, not once per client tick). Size that cap from mesher throughput, e.g. 4-8x threads. Measure mesher capacity first: the queue staying empty says there's headroom. | Directly raises the ceiling. If the 3 meshers can do 1,000+ sections/s, both symptoms go: full detail in flight 4 → 20+ chunk columns/s, and the backlog clears in seconds. Bounded by mesher CPU (not measured). |
| 2 | Re-mesh amplification: neighbours and ancestors re-queued for every new section, coarsest first within a band | Coarse uploads 83/s vs detail-0 21/s in flight; `Pipeline::queue` neighbour re-queue; propagation dirtying ancestors | Re-mesh a neighbour only when its shared border changed. Rate-limit or coalesce ancestor re-meshes, e.g. re-mesh a coarse section at most once per N s while its children stream in. | Fewer jobs per new section (up to 7x fewer). Frees most of the dispatch budget for detail 0. |
| 3 | Dispatch order: nearest band first starves far coarse sections; coarsest-first within a band delays detail 0 | Coverage frozen at 28,288 for the whole return; `pipeline.rs:259-290` | Two queues: detail 0 near the camera nearest-first, and horizon/coarse with a guaranteed share (e.g. 25 % of slots), or by age. | The horizon can't freeze. Recovery after a flight in seconds instead of the backlog's length. |
| 4 | Generation head-of-line: detail-0 pause `break`s the dispatch loop | Coarse jobs 0.9/s in flight vs 10-18/s otherwise; `gen_worker.rs:306`, `lib.rs:1552` | On a detail-0 refusal, skip detail-0 leaves for the rest of the tick and keep picking coarse ones. | The coarse ring ahead fills while flying, the far end isn't half empty, and less is left for the return. Little CPU, since coarse jobs are one noise grid. |
| 5 | Distant generation skipped on 16 % of ticks in flight (`server_has_time()`) | `distant_no_time` 3.2/s out | Engine-side question, so no change yet. Lower priority once 1-4 land. | Small. |
| 6 | Unbounded dirty queue, re-scanned (partial select) every dispatch | 16k entries; O(n) per tick on the actor | A priority structure keyed by band and detail, with the queued set kept. Bound it by dropping sections that are evicted meanwhile. | Actor CPU, which gives more dispatches. Secondary. |

Ruled out by measurement:
- generation supply (138 chunks/s into the octree in flight);
- the legacy backlog (side path);
- the disk-probe gate;
- terminal coarse marks;
- bring-back throttling;
- dropped chunks;
- upload;
- epoch discards.

## What the old LOD does better (`sunrise-oldlod`, `crates/sunrise-client-render/src/lod.rs`)

- **No 3D re-mesh cascade.** A level-0 tile is one chunk column of 16x16 cells from a direct
  density-lattice sample: noise, biomes and surface rules, no chunk generation
  (`sunrise-sim/src/vanillagen/lod.rs:610-617`). One sample means one mesh. Neighbours aren't
  re-meshed, and there are no ancestors to propagate.
- **Mesh intake every frame, with a deep queue.** The queue holds samplers x 32 jobs, and its
  results are taken once per frame (`lod.rs:36-41, 2115, 2714-2774`). DS dispatches 16 per
  20 Hz tick.
- **Coarse stand-ins.** A coarser ancestor draws until its children are ready (`stands_in` and
  `Plan::backdrop`, `lod.rs:490-507`), so coverage never drops. The kept tiles come back
  coarsest first, gated on the same 32-mesh backlog as DS (`lod.rs:91, 2246-2288`).
- **Replans every chunk boundary** (about 1 s) instead of every 64 blocks (`lod.rs:2083-2098,
  2737-2742`).
- **Decoration is separate.** Trees and structures come later, through `request_detail` for
  levels ≤2, at idle priority (`lod.rs:88, 1993-2068`). DS runs `generate_chunk(Features)` for
  every detail-0 chunk outside vanilla range. That isn't the bottleneck now, but it will be once
  meshing is fixed.
- **Caveat on the 56/s.** The old LOD's level-0 area is a square of half-width 16-20 chunks
  (`lod.rs:420-453`). At 1 chunk/s its leading edge should add 32-40 chunk columns/s. The
  measured 56 includes tiles flipping between level 0 and level 1, so the real gap is roughly
  8-10x rather than 13x.

## Subagent claims corrected or not taken

- The generation agent estimated the detail-0 rate as `workers / t_chunk` and suggested
  generation might be the limit. The counters show 41 generated plus 74 loaded chunks/s in
  flight, so generation is not the limit at present.
- The planner agent's main suspect was the disk-probe gate. It was measured at ~0
  (`pick_gated_by_disk`).
- The eviction agent ranked the kept-cache trim and the 128 MiB geometry cap first.
  - The kept cache never trimmed spawn's sections: they came back (48/s) or were adopted from
    disk (114/s).
  - Arena geometry was 41 MB at the end, well under 128 MiB.
  - Both are dropped as causes here.
- The meshing agent derived a 320/s ceiling and concluded "probably not the bottleneck". The
  counters show the ceiling is reached and the dirty queue grows. That is the bottleneck.

## Fixes (2026-12-09, night)

Order: 4, then 1 (the mesh queue and worker feeding), then cancel/dedup, then 2. A better O only
stays if it measures at least as fast. L = desired leaves (~400-700), n = sections waiting to
mesh, k = sections dispatched per tick, d = octree depth (5), W = mesher threads.

### Fix 4: generation dispatch per class

| Operation | Before | After |
|---|---|---|
| Detail-0 paused while picking | `enqueue` refuses, then `break`: the tick ends, no coarse pick | O(1) switch to a coarse-only index with its own cursor; the tick goes on |
| Pick (not paused) | O(L - cursor) scan from `sample_cursor` | unchanged (same scan, same order) |
| Pick (detail 0 paused) | n/a (tick over) | O(L_c - coarse cursor) over the coarse-only index, L_c = coarse leaves |
| Build the coarse index | n/a | O(L), once per replan (the replan is already O(L log L)), rebuilt lazily when the list changes (pointer check, O(1)) |
| Detail-0 refused by `enqueue` | `break` | mark detail 0 blocked for this tick, `continue`: O(1) |

**Result (run `fix4` vs `recon`, same 4K setup): kept.**

| | recon | fix4 |
|---|---|---|
| Full detail in flight (out), chunk columns/s | 3.8 | **11.1** |
| Far end, any detail / full detail | 28,288 / 220 | **31,232 / 656** |
| Coarse generation jobs/s, out | 0.9 | **12.7** |
| Recovery to 95 % of post-fill coverage | never | never |
| Mesh dirty queue, out / back (mean) | 7,914 / 16,131 | 9,291 / 17,132 |
| Flight P99 out / back / hold, ms | 14.47 / 7.77 / 5.24 | 13.99 / 7.51 / 5.55 |

The coarse ring ahead is now generated while flying. Recovery still never happens: the extra
coarse sections join the same mesh backlog, which fix 1 addresses.

### Fix 1: mesh queue and worker feeding

| Operation | Before | After |
|---|---|---|
| Push (queue a section) | O(1) `VecDeque` push + `HashSet` dedup | O(1) bucket push + same dedup |
| Pick per dispatch | O(n) `select_nth_unstable` over the whole queue + O(k log k) sort | O(k) amortised: pop from the lowest non-empty bucket |
| Reprioritise on camera move | implicit: the O(n) select every dispatch | lazy: the ring is recomputed at pop and the entry re-bucketed if stale, O(1), at most once per entry per move |
| Starvation | near bands always first; the far horizon waits for the whole near queue | two classes (near detail 0 by ring; horizon detail ≥1 coarsest then ring); the horizon gets ≥1 of every 4 pops, unused slots go to the other class |
| Worker feeding | ≤16 per mesh request (one per 20 Hz client tick), cap 64 pending | fill every free slot, O(free); also on every completed job (the mesher wakes the actor), cap 4 per thread |
| Len / contains | O(1) | O(1) |

B (buckets) = 256 rings x 5 details, a constant. Emptying a bucket and moving the cursor past
empty buckets costs at most B per camera move, amortised over the pops.

Side effect to watch: with the mesher queue capped at 4 per thread (12), the bring-back gate
(`pending <= 32`) is always open, so bring-back runs 16 per evict pass.

**Result (run `fix1` vs `fix4`): kept for coverage, with a P99 cost to win back.**

| | fix4 | fix1 |
|---|---|---|
| Full detail in flight (out), chunk columns/s | 11.1 | **20.3** |
| Far end, any detail / full detail | 31,232 / 656 | **64,448 / 1,140** |
| Recovery to 95 % of post-fill coverage | never | **0 s** (already there at the turn) |
| Mesh dirty queue mean, out / back / hold | 9,291 / 17,132 / 15,743 | 7,117 / **529 / 5** |
| Meshes done per s, out / back | 359 / 492 | 410 / 981 |
| Mesher busy (thread-seconds per s, 3 threads), out / back | n/a | 0.40 / 1.11 |
| Flight P99 out / back / hold, ms | 13.99 / 7.51 / 5.55 | **14.92 / 10.08 / 6.03** |

- The mesher threads peak at 37 % busy (1.11 of 3 thread-seconds/s), so they never max out.
  The more-threads test isn't needed.
- P99 rose 0.9 ms out and 2.6 ms back. Uploads roughly doubled in the back phase (569/s vs
  244/s), so the frame pays for more uploads. Fix 2 (fewer neighbour re-meshes) cuts that volume.
  If P99 is still up after it, the next step is a per-frame upload budget. That cap didn't bind
  before fix 1, because uploads were starved.
- The order of the mesh queue is approximate after camera moves (an entry whose ring shrank can
  be served up to movement/64 rings late, see `mesh_queue.rs`). The queue now drains in seconds,
  so this doesn't matter in practice.

### Cancel and dedup

| Operation | Before | After |
|---|---|---|
| Re-queue of a queued section | O(1), coalesced by the `queued` set (old `VecDeque` + `HashSet`) | O(1), same coalescing, now inside `MeshQueue` (fix 1 brought it over) |
| A queued section leaves the desired set (evicted, or beyond its detail's eviction distance) | stays queued; at pop an evicted section sends a second empty retire | O(1) lazy cancel at pop: `keep` checks the store (hash lookup) and the last eviction distances; rejected entries are dropped and counted (`mesh_cancelled`) |
| Eviction pass | O(evicted) | O(evicted) + O(1) to record the camera and distances per dimension; no queue scan |

**Result (run `cancel` vs `fix1`): kept.** Coverage is unchanged (far end 64,512 / 1,144; full
detail in flight 19.9/s). 20 stale entries/s are dropped out and 104/s back. The dirty queue max
falls (13.4k -> 12.2k out, 12.9k -> 10.8k back), and P99 improves a little: out 14.92 -> 14.47,
back 10.08 -> 9.53, hold 6.03 -> 5.53 ms.

### Fix 2: neighbour re-mesh only when the shared border changed

| Operation | Before | After |
|---|---|---|
| Section queued: neighbours | all 6 meshed neighbours re-queued, each a full O(N^3) re-mesh (N = 32) | per face, an O(N^2) hash of the border layer the neighbour reads, compared with the hash from the section's last queue; re-queue only on change |
| Memory | none | 48 bytes per stored section (6 x u64), dropped on eviction |
| Parent re-mesh | dirty flags; a parent rebuilt identical (`same_voxels`) is skipped and propagation stops there: O(d) worst case, usually O(1) | unchanged: it already meets the target (`octree_ingest.rs:839-899`) |

**Result (run `fix2` vs `cancel`): kept.**

| | cancel | fix2 |
|---|---|---|
| Full detail in flight (out), chunk columns/s | 19.9 | **26.4** |
| Far end, any detail / full detail | 64,512 / 1,144 | 65,024 / **1,492** |
| Neighbour re-meshes skipped per s, out / back | n/a | 482 / 487 |
| Mesh dirty queue mean, out / back | 7,022 / 449 | **4,332 / 156** |
| Uploads per s, out / back | 223 / 581 | 191 / **341** |
| Mesher busy, back (thread-s/s) | 1.13 | 0.66 |
| Flight P99 out / back / hold, ms | 14.47 / 9.53 / 5.53 | 14.70 / 9.41 / 5.32 |

## Where the fixes leave it (2026-12-09)

| | recon | fix4 | fix1 | cancel | fix2 |
|---|---|---|---|---|---|
| Full detail in flight, chunk columns/s | 3.8 | 11.1 | 20.3 | 19.9 | **26.4** |
| Far end, any detail | 28,288 | 31,232 | 64,448 | 64,512 | **65,024** |
| Far end, full detail | 220 | 656 | 1,140 | 1,144 | **1,492** |
| Recovery to 95 % of post-fill coverage | never | never | 0 s | 0 s | **0 s** |
| Mesh queue mean, back | 16,131 | 17,132 | 529 | 449 | **156** |
| P99 out, ms | 14.47 | 13.99 | 14.92 | 14.47 | 14.70 |
| P99 back, ms | 7.77 | 7.51 | 10.08 | 9.53 | 9.41 |
| P99 hold, ms | 5.24 | 5.55 | 6.03 | 5.53 | 5.32 |

- Full detail in flight is up 7x (3.8 -> 26.4/s; the old LOD measured 56/s, with churn, and its
  geometry predicts 32-40/s).
- The far end is now fully covered: any-detail coverage there exceeds the post-fill level.
- The backlog is gone, so there is nothing left to recover from.
- Fix 3 is not needed: the far horizon no longer fills late.
- **Stutter:** P99 out and hold match the recon baseline. **The return flight is 1.6 ms
  worse** (9.41 vs 7.77), because more is uploaded per second now that meshing keeps up.
  - Next step: a per-frame upload budget. It didn't bind in the earlier test, but uploads now
    run at 341/s in the return phase.
  - Or spread the uploads across frames instead of draining them in the 20 Hz client tick.
- Single 4K runs; P99 noise between identical runs has been about 0.2-0.3 ms.

## What limits full detail in flight at ~26/s, and the return-flight stutter (2026-12-09, late)

**Method.** I added count-only counters (`gen_busy_us`, `server_ticks`, `legacy_spent_us`,
`legacy_over_cap`, gauge `g_gen_workers`) and ran one bench (`limit`, the fix2 build plus the
counters, 4K). The analysis is `python tools/ds_fill_limits.py limit`. The run matches fix2:
full detail out 28.5/s, back 46.6/s; far end 65,024 / 1,504.

### Measured, outbound flight (16 blocks/s)

| What | Value |
|---|---|
| Generation workers | 5, **100 % busy in every phase** (even the hold: coarse jobs keep them full) |
| Generation jobs done per s | detail 0: 2.8 (16-chunk jobs); coarse: 12.8, which share the same 5 workers |
| Full-detail chunks into the octree per s | loaded (vanilla, incl. re-sends) 76, saved 25, **generated 9** |
| Legacy ingest budget | 3,595 of 4,000 µs per server tick (90 %); passes over budget 11.7/s |
| Legacy backlog at its 512 cap | 0 % of frames (it no longer fills) |
| Ticks where distant dispatch is skipped (`!server_has_time()`) | 12 % out, 8 % back, 0 % hold |
| Generation jobs in flight | 56 mean, cap 100: the queue is never empty |

The ring needs about 48 new full-detail chunk columns/s. Vanilla's leading edge supplies about
25 of them (render distance 12, 1 chunk/s). The rest, out to 384 blocks, must come from disk or
the generator, and only 34/s did (25 saved + 9 generated).

Caveat on "saved": the bench world has been flown many times, so chunks along the path are
saved. **In a fresh world the 25 saved/s would become generation work.** Measured here, that is
a generator doing about 9/s.

**The bottleneck is generation CPU.** All 5 workers are pinned, and detail-0 jobs
(`generate_chunk(Features)` for 16 chunks each) queue behind coarse jobs on the same workers.
- Dispatch is not the limit: the job queue is never empty.
- The skipped ticks don't matter while the queue is full.
- Ingest, meshing and upload all have headroom: meshers are at 37 % busy, the mesh queue mean
  on the return is 156, and the legacy backlog is no longer at its cap.

### The return-flight stutter

| Frames (return flight) | ≥ P99 (9.76 ms, n = 430) | the rest |
|---|---|---|
| Frames with any upload | **80 %** | 3 % |
| Sections uploaded (mean) | 22 | 1 |
| Quad bytes uploaded | 293 KB | 10 KB |
| Node/metadata flush bytes | 284 KB | 12 KB |
| `upload_us` (mean) | 310 | 9 |
| **`flush_us`** (mean) | **2,104** | 81 |

The hold shows the same, at lower volume: 97 % of P99 frames are upload frames, with flush at
1,954 µs for only 4 sections.
- So the P99 frames are the 20 Hz upload passes, and the cost is the **flush**: about 2 ms per
  pass, almost independent of how much changed.
- The earlier partial-upload test cut flush bytes 98 % without cutting flush time. The time is
  CPU work over the whole node tree (`resolved_children_of`, see `ds-stutter.md`), not bytes.
- Fix 1 made meshing keep up, so more ticks carry an upload. Each one pays the ~2 ms flush, and
  that's why the return-flight P99 rose.

### Options ranked (expected gain, then cost)

| Rank | Option | Full-detail fill gain | Cost | Stutter effect |
|---|---|---|---|---|
| 1 | **b. More generation workers** | High. Workers are the bottleneck and the gate scales with W. 5 -> 8 (`Aggressive` on 16 threads) should give about +50-60 % detail-0 throughput, roughly 28 -> 40-45/s here, less in a fresh world. | Very low: the `thread_preset` setting already exists. Needs one bench. | Can worsen it: 13 far-terrain threads on 8 cores / 16 threads compete with the render and server threads. Prevent it: generation threads at below-normal OS priority, and at least 3 logical threads always left for the game (see the design below). |
| 2 | **c. Velocity look-ahead** | Moderate. With the workers saturated, order matters: generating ahead of the flight direction first turns the work that's possible into ring the player will see, not sides that are about to be evicted. Shift the planner's priority centre by about velocity x 8 s. | Low: planner sort key only. | None. |
| 3 | **d. Surface-only full detail for the outer ring** | Highest ceiling. This is how the old LOD reaches 56/s: a noise lattice with no features costs a small fraction of `generate_chunk(Features)`. With it the outer ring (192-384 blocks) is cheap, and 48/s is easily reached even in a fresh world. | High: a new path from surface columns to 3D voxels. Trees and structures would only appear when a decorated pass replaces it later (the old LOD does that at idle priority). Visible pop-in of trees in the outer ring. | Indirect: more sections/s means more upload passes, which matters only while flush is a fixed ~2 ms. |
| 4 | **a. Ingest scan outside `rt.inner`** | Low for fill. It frees server-tick time (90 % of the 4 ms legacy budget in flight) and would remove most of the 12 % skipped dispatch ticks, but the worker queue is already full. | Medium: split scan and insert, keep the store consistent. | Helps: shorter `rt.inner` holds mean fewer lock waits on the render side (they were 8-12 % of P99 frame excess). |
| 5 | **e. Spreading uploads across frames** | None. | Low to medium. | **Makes it worse as things stand.** The flush costs about 2 ms per pass whatever the size, so spreading one 20 Hz pass over several frames multiplies the flushes. Do it only after the flush is incremental. |

**What actually fixes the stutter** (not on the list): make the node-table flush incremental, so
it touches only the ancestors of changed sections, O(changed x depth) instead of O(tree). After
that, (e) helps and (b)/(d) stop costing P99.

**Order I'd suggest:**
1. b: a setting change and one bench.
2. c.
3. The incremental flush, with e after it.
4. d, if a fresh world still falls short of 48/s.
5. a, mainly for lock waits.

**Which changes worsen stutter, and the guard for each:**
- b, through CPU contention. Guard: below-normal thread priority and a reserved game share.
- d, and anything else that raises sections/s, while flush is a fixed cost per pass. Guard: the
  incremental flush first, or coalesce upload passes to at most N per second.
- e, before the flush is incremental. Guard: don't do it first.

### Design: an aggressiveness preset (not built)

Extend the existing `thread_preset` setting (`config.rs:29-104`, DH's five levels, default
`Balanced`) rather than adding a second one. Each level picks a profile:

- **Far-terrain threads** T = `ceil(L x pct)`, where L = logical CPUs and pct is MinimalImpact
  0.10, Low 0.25, Balanced 0.50, Aggressive 0.75, Whole CPU 1.0. Clamp T to `2..=L-3`, so the
  render, server and main threads always keep 3 logical CPUs.
- **Meshers** M = `clamp(round(0.35 x T), 1, 4)`.
- **Generation workers** W = `max(1, T - M)`. Meshers peaked at 37 % busy with 3, so they need
  a smaller share than generation.
- **Legacy ingest budget per server tick:** 2 / 3 / 4 / 6 / 8 ms.
- **Upload budget per frame** (once the flush is incremental): 0.5 / 0.75 / 1 / 2 / 3 ms.
- **Generation thread priority:** below normal up to Balanced; normal above it.
- **Run-time ratio:** 0.5 for MinimalImpact, as today.

| Logical CPUs | Low (T: W + M) | Balanced (T: W + M) | Aggressive (T: W + M) |
|---|---|---|---|
| 4 | 1 (W 1; meshing shares it) | 1 (same) | 1 (same) |
| 8 | 2: 1 + 1 | 4: 3 + 1 (as today) | 5: 3 + 2 |
| 16 (i9-11900K) | 4: 3 + 1 | 8: 5 + 3 (as today) | **12: 8 + 4** |
| 32 | 8: 5 + 3 | 16: 12 + 4 | 24: 20 + 4 |

- On 4 threads the clamp leaves one far-terrain thread. Generation and meshing then share it
  (meshing jobs first): small machines are already throttled (`is_small_machine`).
- The default stays Balanced, which keeps today's numbers on 8 and 16 threads.
- The first test is Aggressive on this machine (W 8): one bench, with fill rate and P99 compared
  against `limit`.

## Incremental node-table flush (2026-12-09, night): kept

`gpu_arena.rs`, `IncTree`:
- **Journal.** The arena journals residency changes: upload, retire, known-empty mark and forget.
- **Apply.** At flush time each change links or unlinks one node path, O(d). It updates the
  resolved-octant masks from the 8 children per level and walks up only while a parent's mask
  changed.
- **Dirty tracking.** Every slot whose record changed sets a per-slot flag and is pushed to a
  dirty list.
- **Writes.** The flush sorts that list, compares each slot's visible record with a shadow of
  the GPU copy, and writes merged runs (gaps of up to 16 unchanged nodes are bridged). Nothing
  per flush is O(resident).
- **Full rebuild,** only on a new dimension or new y bounds, a replaced buffer, cleared coverage
  or a failed flush.
- **Roots** are rewritten only when they change.

Test `incremental_node_table_matches_from_scratch_rebuild`: 3,000 random uploads, replacements,
retirements and known-empty changes. Checked every 11 steps:
- the resolution masks equal a from-scratch build;
- every slot of the GPU shadow equals its recomputed visible record;
- what traversal reaches equals the original `build_node_tree`.

| Run (4K, same flight) | limit | incflush |
|---|---|---|
| Flush per upload frame, out / back / hold, µs | 1,587 / 2,120 / 1,872 | **72 / 78 / 13** |
| Flush bytes per upload frame, back | 309,782 | **2,849** |
| P99 out / back / hold, ms | 15.09 / 9.60 / 5.40 | **13.27 / 7.76 / 3.82** |
| Full detail in flight, chunk columns/s | 28.5 | 28.4 |
| Far end, any / full detail | 65,024 / 1,504 | 62,976 / 1,484 |

- The return-flight P99 is back to the pre-fix baseline (7.77 ms in `recon`), now with 7x the
  fill rate.
- Outbound and hold P99 are better than any earlier run.
- The far end's any-detail coverage is 3 % lower: within this single run's noise, not
  investigated.

## CPU load preset (2026-12-09, evening): kept, but Aggressive doesn't pay off yet

`thread_preset` (the existing DH-style levels: Minimal / Low / Balanced / Aggressive / Max) now
sets a `CpuProfile` (`config.rs`), scaled to the logical CPU count L:
- **Far-terrain threads:** `ceil(L x pct)`, capped at `L - 3`, so the game keeps 3.
- **Meshers:** today's count, halved at Minimal and Low.
- **Generation workers:** the rest.
- **Legacy ingest budget per server tick:** 2 / 3 / 4 / 6 / 8 ms.
- **Upload budget per pass:** 0.5 / 0.75 / 1 / 2 / 3 ms. What doesn't fit goes back ahead of
  newer builds (`upload_deferred`).

On 16 threads Balanced stays at 5 + 3 (as before) and Aggressive is 9 + 3. Also:
- **Priority:** generation workers run at below-normal priority (Windows `SetThreadPriority`; a
  no-op elsewhere; the mod API exposes no priority call).
- **Voxy-style throttle:** once per server tick, if the server lacks tick time or the smoothed
  frame time is above 25 ms, the workers' run-time share drops 10 points (floor 50 %). It
  recovers 5 points per tick (`g_throttle_pct`).
- **Bench option:** `ds_bench.py --ds-cmd "ds threads aggressive"` sets the preset before the
  fill.

| Run (4K, look-ahead off) | incflush (old build) | bal | aggr | bal2 (mesher queue 10/thread) | aggr2 (same) |
|---|---|---|---|---|---|
| Full detail out, chunk columns/s | 28.4 | 28.2 | 8.2 | 28.7 | 15.0 |
| Far end, any / full | 62,976 / 1,484 | 65,024 / 1,492 | 31,744 / 456 | 65,024 / 1,492 | 61,696 / 912 |
| Detail-0 gen jobs/s, out | 2.9 | 2.6 | 4.2 | 2.5 | 4.0 |
| Ingest queue mean, out | | 5 | 115 | | |
| Meshes/s, out | 475 | 465 | 242 | 581 | 315 |
| P99 out / back / hold, ms | 13.27 / 7.76 / 3.82 | 14.47 / 7.38 / 3.67 | 13.13 / 9.29 / 4.58 | 16.07 / 7.55 | 15.83 / 9.62 |

- **Aggressive generates more but fills less.** The extra chunks saturate the single ingest
  actor (queue 115 vs 5).
  - Each actor iteration dispatches one top-up of the mesher queue. With long iterations the
    meshers drain it and wait, so meshing falls to about 240/s and the dirty queue reaches 19.5k.
  - A deeper mesher queue (10/thread) halves the loss but costs Balanced 1.6 ms of outbound P99,
    so it's reverted (4/thread stays).
- **Before more workers can help, the ingest actor has to stop starving mesh dispatch.** For
  example: dispatch between chunk sub-batches, a second ingest actor per region, or moving the
  legacy ingest off the server thread (option a).
- **Balanced on the new build** keeps the fill. Its P99 is within the spread of earlier runs
  (outbound 13.3-15.1 ms across `recon`..`incflush`), and the return is slightly better.

## Velocity look-ahead (2026-12-09, evening): reverted

The planner's generation order was centred on a focus point instead of the camera: camera +
velocity x 8 s, at most 256 blocks. Velocity was the displacement since the previous 64-block
rebuild over its age. Bands, split rings and eviction stayed camera-centred.

| Run (4K, Balanced) | bal (off) | ahead (on) |
|---|---|---|
| Full detail out / back, chunk columns/s | 28.2 / 46.2 | 25.8 / 44.4 |
| Far end, any / full | 65,024 / 1,492 | 65,024 / 1,416 |
| P99 out / back / hold, ms | 14.47 / 7.38 / 3.67 | 14.03 / 7.18 / 3.70 |

- **Fill got slower, so it's reverted.** The P99 changes are within run noise.
- **Likely reason:** with the 5 workers saturated, leaves ahead are generated before the
  near-side ring. The ring is what turns into full detail soonest, and it's what the coverage
  metric (and the eye) counts.
- **Revisit** once generation has headroom. Look-ahead only reorders a fixed amount of work.

## Uploads spread across frames (2026-12-09, evening): kept

`prepare_draws` now uploads up to 4 pending sections per frame (cap 400 µs) and flushes. The
flush is cheap since the incremental node table. The 20 Hz tick still creates and grows the
arena, publishes tables and drains whatever is left.
- The host's storage-buffer writes need only a shared reference, so this needed no engine change.
- `DS_FRAME_UPLOADS=0` keeps everything in the tick, for A/B runs.

| Run (4K, Balanced) | bal (tick only) | frameup |
|---|---|---|
| P99 out / back / hold, ms | 14.47 / 7.38 / 3.67 | **13.76 / 7.24** / 4.01 |
| Upload frames among P99 frames vs other frames, out | 53 % vs 4 % | 31 % vs 17 % |
| Quad bytes on P99 frames, back | 176 KB | 62 KB |
| Full detail out, chunk columns/s | 28.2 | 28.2 |

Uploads are no longer concentrated in the P99 frames, and outbound and return P99 improved. The
hold's +0.3 ms is within run noise.

## Surface stage and the surface-only distance (2026-12-10)

Plan step 2, after Session B's research (`ds-research/docs/research/summary.md`, idea 1).
- **Surface stage:** already in the code. `distant_generation_stage` = Surface skips
  `generate_chunk` and samples one Exact grid per detail-0 job.
- **Benched with no code change** (the bench gained `--ds-setting`).
- **Then made distance-based:**
  - New settings "Far Terrain Detail" (Surface by default, or Full) and "Surface-Only Beyond"
    (0 = render distance + 4).
  - Detail-0 jobs whose nearest point is beyond that distance use Surface. Closer jobs keep the
    stage setting (Features by default).
- **New counters:** generation time split by detail-0 vs coarse jobs; ingest actor loops and
  busy time by phase.

Prediction (written before the run): Surface cuts detail-0 generation about 10x by work count, so
full-detail columns should go 29 -> 40-55/s, capped by the actor and mesh dispatch, and median
latency 5 -> about 2 s.

| Seed 1234, Balanced, 4K | b0 (Features) | surf (Surface everywhere) | dist (Features within 16 chunks, Surface beyond) |
|---|---|---|---|
| New far columns/s out, any / full | 257 / 28.5 | 290 / **34.2** | 265 / 23.8 |
| Latency out, p50 / p90, s | 5.5 / 17.3 | **1.5 / 8.0** | 5.6 / 16.3 |
| P99 out / back / hold, ms | 13.8 / 10.0 / 5.4 | **13.3 / 6.4 / 3.6** | 15.1 / 8.7 / 5.4 |
| Detail-0 / coarse jobs/s, out | 2.3 / 11.2 | 3.8 / 14.6 | 2.5 / 11.6 |

Why the fill prediction missed, from the new counters (`dist`):
- **Coarse jobs, not detail-0, take the generation time.** Out-flight generation time was
  4.01 worker-s/s on coarse jobs (345 ms each) against 0.75 on detail-0 jobs (306 ms each,
  partly Features).
  - Surface detail-0 jobs cost 100-150 ms (fill and hold).
  - With all 5 workers busy, making detail 0 cheaper frees about 15 % of the pool, which is why
    full-detail fill rose only 20 %.
  - The next generation lever is the coarse Approximate grid at about 300 ms per job: plan
    step 3.
- **The actor is not saturated on Balanced:** 0.46 busy-s/s out, 49 loops/s, 9.4 ms per loop
  (chunks 0.24, propagate 0.16, grids 0.04, mesh 0.02).
- **Latency falls only when the first ring past the render distance is Surface.** That ring is
  what appears first. With Features up to render distance + 4 it stays on the slow path (16
  generated chunks per job, about 1.8 s), and the median stays at 5.6 s.
  - Surface everywhere past the vanilla edge cuts the median to 1.5 s.
  - The distance-based version is kept as a setting, but its default needs Daniel's call.
    Surface from the render distance itself measures best.

## Mesh top-ups between ingest sub-batches (2026-12-10): no gain, reverted

Research idea 2 / 03 P1: the actor refilled the mesher queue after every 8 chunks and 4 grids,
with the newest camera, instead of once per loop.

Prediction: the meshers sat 83 % idle while 2.3k sections waited, so meshes/s should rise from 523
to 700-900 and median latency fall from 1.5 to about 1 s.

Result (`subb2`, Surface everywhere, Balanced):

| | surf (4K) | subb2 (1080p) |
|---|---|---|
| Meshes/s out | 523 | 521 |
| Full-detail columns/s out | 34.2 | 33.9 |
| Latency out, p50 / p90 | 1.5 / 8.0 s | 1.2 / 10.0 s |
| Mesher queue mean, of 12 | 1 | 1 |

The display came back at 1080p for `subb2`, so P99 can't be compared from here on. The first
`subb` run hung: DS's render hook stopped being called after frame 234 while the game and both
ticks went on. It did not reproduce on a rerun of the same build, and there was no log or panic.

Why the prediction missed:
- **The meshers aren't starved by the actor's loop on Balanced.** The actor is idle about half the
  time (0.48 busy-s/s), and the mesher queue still averages 1 of 12.
- **Half of the 521 "meshes"/s are empty sections being retired** (244/s), so real jobs run at
  about 280/s. That is close to 20 dispatches/s x 12, as if dispatch only ran on the 20 Hz client
  tick, yet the mesher refill path reads correctly.
- **Next step:** count dispatch calls, jobs and empty pops (counters added with the next change).

## Loaded-chunk intake budget (2026-12-10): no gain, reverted

Research idea 3: instead of a fixed `CHUNKS_PER_TICK` = 4 per server tick, loaded chunks were
taken in batches of 4 until 1.5 ms was spent (at most 64 per tick).
- **Prediction:** faster spawn intake, little change in flight.
- **Result** (`intake` vs `subb2`, 1080p):
  - Loaded chunks in flight 77 vs 76/s; full detail out 33.6 vs 33.9/s.
  - Latency out p50 / p90: 1.8 / 9.4 vs 1.2 / 10.0 s; P99 out 13.17 vs 13.58 ms. All within run
    noise.
  - Vanilla loads about 76 chunks/s on this route, so the cap wasn't binding.
- **Verdict:** reverted, since it adds server-thread time with no measured gain. It may still help
  teleport or join bursts, which this bench doesn't measure.

Dispatch counters (kept; `intake`, out):
- 71 dispatch calls/s, 263 jobs/s, 94 empty sections/s, 3.7 jobs per call; mesher busy about
  0.5 of 3 threads.
- Dispatch keeps finding work, so the queue isn't stranded: lanes and the `queued` set are
  consistent.
- The dirty queue (2.9k) drains at about 357 sections/s, which is about 8 s and matches the
  latency p90 of 8-10 s.
- Why the meshers still idle between refills needs per-hop latency stamps. That is plan step 6;
  the research has the hop list in 06-latency.md.

## Per-chunk publishing of generated chunks (2026-12-10): worse, reverted

Research idea 4:
- Each saved or generated chunk of a running detail-0 job went into a `partial` list as soon as it
  existed. The server drain ingested it if its job was still current, and the throttle sleep moved
  after the publish.
- Prediction: about 1 s less median latency with default settings (Features within render
  distance + 4).

| Seed 1234, Balanced, 1080p, default settings | dist1080 (before) | pub1080 |
|---|---|---|
| Full-detail columns/s out | 31.5 | 28.0 |
| Latency out, p50 / p90 | 2.4 / 12.5 s | 4.6 / 11.5 s |
| P99 out / back, ms | 14.4 / 7.2 | 15.3 / 8.5 |

Every metric moved the wrong way, so it's reverted.

**Run-to-run noise warning:** the same `dist` build gave a median latency of 5.6 s at 4K (`dist-1234`)
and 2.4 s at 1080p (`dist1080`). Latency medians and differences of about 10 % in full-detail rate
are within noise for single runs. Small effects need 2-3 runs each before a keep/revert call.

## RAM gauges and legacy 2D store eviction (2026-12-10): kept

Research 02 §6 items 0 and 5.

New gauges, updated once a second:
- `g_oct_sections`, `g_oct_bytes` (index heap + palette + map entry, approximate)
- `g_kept_bytes`
- `g_column_ys` (`distant_column_ys` entries)
- `g_legacy_sections`, `g_legacy_bytes`

At the end of a 2,000-block flight (`ram1080`), DS adds about 760 MB of RSS over DS-off:
- Octree: 156 MiB (11.2k sections).
- Kept cache: 127 MiB, at its 128 MiB budget.
- Legacy 2D store: 45 MiB (712 sections).
- `distant_column_ys`: 152k entries, about 4 MB.
- About 430 MiB is not covered by these gauges. That's the next RAM question (candidates:
  generator caches per worker, mesh and upload buffers, the GPU arena's CPU side).

Legacy store eviction:
- **Before:** it was never evicted. Only `api.rs:598` removed sections, so it grew with every
  block flown.
- **Change:** every 5 s per dimension, sections farther than the far-terrain radius + 25 % from
  every player are dropped. It is an in-memory cache fed by ingest (the octree is what's drawn).
- **No `dirty_save` guard:** the first try kept `dirty_save` sections and evicted nothing
  (`evict4k`), because every column write sets the flag and only API writes save, immediately.

| 4,000-block flight, 1080p | evict4k (guarded, no eviction) | evict4k2 |
|---|---|---|
| Legacy store at 2,400 / 3,200 / 4,000 blocks | 40 / 49 / 58 MiB | 38 / 31 / 31 MiB |
| Legacy store at the end | 74 MiB | 44 MiB |
| Full-detail columns/s out | 30.4 | 30.5 |
| P99 out / back, ms | 14.3 / 7.4 | 14.6 / 7.5 |

The store now plateaus around the area within the radius.

Same build run twice for noise (`dist1080`, `ram1080`): full-detail rate 31.5 vs 31.1/s, P99 out
14.4 vs 14.2 ms, but median latency 2.4 vs 4.1 s. Single-run latency medians are not decisive.

Skipped for now:
- **Uniform sky sections (item 2):** a 16³ vanilla section is one eighth of a 32³ octree section,
  so this needs a compaction pass or a change to unwritten voxels' light. That touches meshing,
  for about 9 MiB.
- **Per-chunk `distant_column_ys` (item 6):** about 4 MB here.
