# Distant Sunrises flight stutter: audit and suspects

The symptom: flying over new terrain with DS on gives frame-time spikes. On the desktop at 720p
(`head-pc`), out-flight frame P99 is 14.6 ms against 6.5 ms for the old far terrain (max frame
220 ms). P50 is only ~0.8 ms worse. On the laptop, the slow frames' time was *waiting* (wall minus
thread CPU, under 1 ms of CPU) in the engine laps `pr_frame` and `r_draw_lists`, with the GPU
idle. Making DS's server-side ingest faster made the spikes worse. Measurements:
[ds-bench.md](ds-bench.md); decisions: [ds-log.md](ds-log.md).

## How the audit was done (2026-12-09)

Read-only, while the 1080p benches ran (no builds, nothing CPU-heavy).

1. Inventory: the DS mod's 33 source and shader files (31,488 lines, plus `frame_log.rs`) and
   the 72 runtime engine files PR #7186 touched (121,418 lines; tests, docs, vocab change notes,
   CI lists and the `cargo-sunrise-mod` tool left out). Split into 124 chunks of ~1,500 lines.
2. One Haiku agent per chunk: a mechanical pass flagging every lock, allocation, buffer
   operation, arena growth, pipeline creation, channel, wait, file I/O and hot-path log line,
   with its function, its caller and whether it runs per frame or tick. 5,286 flags in all; no
   chunk failed.
3. One Sonnet agent per subsystem, reading every line of its files and the flags for them.
   The DS subsystems were the render bridge, the GPU arena and uploads, the ingest actor, octree
   ingest with the API, the mesher, planner and eviction, and storage. Three more covered the
   engine: the client and mod-host path, server-side generation, and shader packs. Those three
   read the PR's diffs plus the per-frame functions, since the engine files are too large to
   read whole. Each agent ranked suspects, said what the frame log should show if a suspect is
   the cause, and listed what it ruled out.
4. I checked the top suspects against the code myself (below). Two subagent claims were wrong
   and are dropped or corrected:
   - The ingest *actor* never takes `rt.inner` (`pipeline.rs` doesn't reference it). The holder
     is the server thread.
   - It isn't established that `client_tick_pre` runs on the render thread. The frame log's wait
     sites will show it.

Status of each suspect: **open** until the frame log (`framelog-1080`) has been matched against
the spike frames; then **confirmed** or **ruled out**.

## Ranked suspects

### 1. Server thread holds `rt.inner` across uncapped ingest loops; the render thread blocks on it (high)

- **Holder (server thread):**
  - `ingest_chunk_snapshots` (`lib.rs:920-930`) takes `rt.inner` once and runs the whole column
    scan (`ingest_chunk_snapshots_into`) for every chunk passed in. Callers: loaded chunks
    (`lib.rs:915`), and *all* saved and generated chunks of *all* gen results drained this tick
    (`lib.rs:1519`, `lib.rs:1539`).
  - `drain_gen_results` (`lib.rs:1500`) takes it again at `lib.rs:1559` and holds it across the
    per-cell loop over every finished result (up to 32x32 cells each: column spans, colours,
    `set_cell`). `drain_for_dim` hands it every buffered result at once.
  - No time cap or batching applies to either.
- **Waiters (render thread):**
  - `render_fog` (`lib.rs:433`), inside `pr_frame`.
  - `begin_render_frame` (`render_bridge.rs:1771`, via `prepare_render_buffers`), inside
    `r_draw_lists`.
  - `submit_pack_uniforms` (`render_bridge.rs:1521`), inside `pr_frame`, only with a shader pack.

  These are exactly the two laps that held the waited time on the laptop.
- **Why it scales with arrival:** hold length is linear in the chunks and cells drained that
  tick. Faster ingest means more results per drain, and a slow tick means a bigger backlog for
  the next drain.
- **Evidence so far:** code read (verified). `head-pc`'s end-of-run phase maxima give upper
  bounds, since the phases also contain work outside the lock: `gen_drain` peaked at 163.8 ms in
  one tick, `loaded` at 243 ms, `loaded_legacy` at 44.9 ms.
- **Frame-log signature:**
  - `render_wait_us` ≈ `render_wait_max_us` ≈ the frame's excess over P50.
  - `render_wait_site` = `lib.rs:433` or `render_bridge.rs:1771`.
  - `hold_max_us` ≥ the wait, with `hold_site` = `lib.rs:927` or `lib.rs:1559` and
    `hold_thread` = the server thread.

### 2. Server thread holds `rt.inner` across the fill-cursor scan and plan rebuild (medium)

- **Holder:** `sample_distant_sections` takes it through `lock_current_world_generator`
  (`lib.rs:1307-1352`, `lib.rs:1388-1412`) and runs `pick_distant_target_scan`
  (`lib.rs:1208-1255`) once per enqueued job.
- **The scan:** it starts at `sample_cursor`, and an in-flight leaf pins the cursor, so covered
  leaves behind it are re-evaluated on every pick. After each 64-block recentre the plan is
  rebuilt under the same lock.
- **Evidence:** `head-pc` re-walked 4.4 M covered leaves for 8.2 s of scan time across the run.
  The laptop's covered-leaf memo cut this 12x without moving the table, which argues for a
  secondary role.
- **Frame-log signature:** `hold_site` = `lib.rs:1307` or `lib.rs:1388`. Spikes cluster after
  recentres (every ~64 blocks of `cam_z`).

### 3. `propagate_up` over all dirty sections in one `rt.inner` hold (medium-low)

- `lib.rs:831-837`. Per dirty section it clones the child's columns and downsamples up to 6
  levels (`lod.rs:606-650`). The dirty count grows with sections ingested that tick.
- **Frame-log signature:** `hold_site` = `lib.rs:832`.

### 4. Lock barging amplifies 1-3 (medium-low)

- `tick_server_dimension` takes `rt.inner` at least 8 times per tick (`lib.rs:650`, `686`, `737`,
  `782`, `809`, `832`, ...), and the sampler re-locks it once per loop iteration. `std::sync::Mutex`
  isn't fair, so the render thread can lose several consecutive races.
- **Frame-log signature:** `render_wait_max_us` clearly larger than `hold_max_us`.

### 5. `host.on(MOD_ID)` reads a file and re-resolves dependencies on every call (low; engine)

- **Mechanism (verified):** `host.on` → `ModsState::code_disabled`
  (`sunrise-gameplay-common/src/game/modding/mods/mod.rs:252`). It returns early only for an
  auto-required built-in, which DS isn't. Otherwise it calls `resolver_required_builtins`, which
  runs `Overrides::read` (`sunrise-mod-package/src/dependencies.rs:460`, a `read_to_string` that
  normally comes back NotFound) and `resolve_effective_mods` over every manifest.
- DS calls it at the top of every hook: several times per frame on the render thread, and per
  tick.
- **Doesn't scale with arrival**, but a file open on Windows can stall (antivirus, or the disk
  busy with DS's own fsync'ing IO worker, which does scale with arrival).
- **Not visible in the frame log columns.** It needs its own timer.

### 6. CPU oversubscription by DS worker threads (low)

- Gen workers, mesher and actor run at default priority, flat out, and don't call
  `sunrise_threads::behind_server()` / `idle_current()`. Preemption counts as "waited" too.
- **Frame-log signature:** spikes with `render_wait_us` ≈ 0 and no large hold. Weak fit: the
  waited time sits in two specific laps, and the desktop has 16 threads.

### 7. GPU arena growth (low)

- `gpu_arena.rs:915-1110` creates the new buffers and queues GPU-to-GPU copies. Each buffer
  doubles, so a run has only a handful of growth events: at most a few of the worst frames, not
  the P99.
- **Frame-log signature:** `grow_events` > 0 on the max frames.

### 8. Upload and flush bursts on the client tick, applied by the engine's `flush_mod_storage` (low)

- **DS side:** `try_upload_pending` (`render_bridge.rs:770-915`) does a full node-tree rewrite
  whenever anything changed.
- **Engine side:** `flush_mod_storage` (`draw_frame.rs:1301` → `mod_storage.rs:242-288`) turns
  each queued write into one `queue.write_buffer` with its own staging, plus extra submits.
- **Against it:** the laptop measured 0.3 ms of upload and 2.5 ms of flush per tick, and the
  1 MiB/tick budget changed nothing.
- **Frame-log signature:** spikes with large `upload_*` and `flush_bytes` and `render_wait_us`
  ≈ 0.

### Side finding (not a render-thread stall)

- `for (key, section) in std::mem::take(&mut *lock(&PENDING_SECTIONS))` (`render_bridge.rs:844`)
  keeps the guard alive for the whole upload loop: temporaries in a `for` head live until the
  loop ends. The ingest actor's `submit_built_section` therefore blocks during every upload
  batch, and completions arrive in bursts.
- Cheap fix: take the Vec in its own statement.

## Ruled out by the audit (code read)

- **Mesher, bakery, colors:** no lock shared with the render thread. Workers only hand results
  to the actor.
- **Storage / IO worker:** all file I/O is on the IO thread, outside any lock the render thread
  takes. Its `IoShared.state` hold inside `begin_render_frame` is microseconds.
- **Network:** inactive in single player.
- **Shader-pack and shader-translation changes in PR #7186:** load-time, or pack-only per-frame
  work. Nothing that DS state can re-trigger mid-flight.
- **Engine hook dispatch:** lock-free fast path.
- **Engine-side detached generator:** runs on DS worker threads, and its locks are pool-internal.
- **`ARENA`, `PENDING_TABLES`, `FRAME`, `PREPARED`, `SSAO`:** taken only by the render/game
  thread in steady state.

## Verdicts from the frame log (`framelog-1080`)

`tools/ds_frame_spikes.py run/ds-bench/framelog-1080 --spike-ms 0` (spike = over the phase's own
P99): out-flight 291 spike frames over 14.7 ms, back-flight 365 over 8.8 ms.

| | Spike frames | Other frames |
|---|---|---|
| render-thread wait > 1 ms (out / back) | 42 % / 46 % | 7.5 % / 3.2 % |
| `rt.inner` held > 5 ms by another thread (out / back) | 34 % / 40 % | 1.1 % / 0 % |
| mean render-thread wait (out) | 5.3 ms | 0.22 ms |
| mean upload quad bytes (out) | 39 KB | 4 KB |

- Every hold over 2 ms in the whole run (4,793) is `lib.rs:927` (`ingest_chunk_snapshots`) on the
  server thread; the longest is 42 ms. Render-thread wait sites: `lib.rs:433` (`render_fog`,
  7,802 frames), `render_bridge.rs:1771` (`begin_render_frame`, 5,080), and `lib.rs:285/314/330`
  (client chunk events and `client_tick_pre`, so the client tick does run on the render thread).
- The lock waits account for 31 % (out) / 40 % (back) of the spike frames' time over P50; the rest
  isn't in these columns (spike frames also carry ~9x the upload bytes, so the client tick's
  upload/flush CPU is the next-largest share).

| # | Suspect | Verdict |
|---|---|---|
| 1 | `rt.inner` held across uncapped ingest | **Confirmed** for `ingest_chunk_snapshots` (`lib.rs:927`). The `drain_gen_results` loop (`:1559`) never held it over 2 ms. |
| 2 | Fill-cursor scan / plan rebuild under `rt.inner` | **Ruled out** as a spike cause: no hold over 2 ms at `lib.rs:1307`/`1388`. |
| 3 | `propagate_up` under one hold | **Minor**: 2 spike holds at `lib.rs:832` in the back-flight, none over 5 ms in the out-flight. |
| 4 | Lock barging | **Not needed**: spike-frame waits (5.3 ms mean) are below the holds (6.0 ms mean). |
| 5 | `host.on` file read | **Not measured** (no column). Skipped for now, by Daniel's call. |
| 6 | CPU oversubscription | **Not supported**: spike frames are dominated by lock waits and uploads, not unexplained gaps. |
| 7 | Arena growth | **Ruled out**: no growth event in any flight phase (the arena stops growing during the spawn fill). |
| 8 | Upload / flush bursts | **Contributor**: spike frames carry ~9x the upload bytes (out) and the upload-bytes correlation with frame time is 0.29-0.46; it's CPU on the render thread, not a wait. |
| side | `PENDING_SECTIONS` guard across the upload loop | **Fixed** with the lock budget (below). |

## Fix and result (`lockbudget-1080`)

- `ingest_chunk_snapshots` (`lib.rs`): new chunks join a per-dimension backlog; each server tick
  works it down within 4 ms (`LEGACY_INGEST_BUDGET`), taking `rt.inner` per batch and releasing it
  once a batch passes 1 ms (`LEGACY_INGEST_HOLD`). Past 512 waiting chunks the budget is ignored
  (still per batch) so the backlog can't grow without bound. Cleared on level unload / world close.
- `drain_gen_results`: one `rt.inner` hold per result instead of one across all results.
- `render_bridge.rs` upload loop: the `PENDING_SECTIONS` batch is taken in its own statement.

| | `framelog-1080` | `lockbudget-1080` |
|---|---|---|
| out-flight frame P50 / P99 | 3.58 / 14.78 ms | 3.58 / **12.58** ms |
| back-flight P50 / P99 | 3.02 / 8.88 ms | 2.99 / 8.35 ms |
| hold P99 | 6.14 ms | 6.62 ms |
| fill t50 / t90 | 80.4 / 117.4 s | 82.6 / 118.6 s |
| longest `rt.inner` hold | 42.0 ms | 5.6 ms |
| holds over 2 ms | 4,793 | 92 |
| spike frames with a hold over 5 ms (out) | 34 % | 0 % |
| mean render wait on spike frames (out) | 5.3 ms | 2.4 ms |

Kept. The old LOD's out-flight P99 at 1080p is 7.1 ms, so about a quarter to a third of the excess over the old LOD is gone (14.5-14.8 -> 12.6 vs 7.1 ms). What's left
on spike frames: render-thread lock waits now explain only 14-16 % of the excess; the spike frames
carry 5-10x the upload bytes of other frames, so the client tick's upload and node-tree flush on the
render thread is the next thing to cut. The backlog length is now in the frame log
(`legacy_backlog`, `legacy_backlog_max`; not yet measured: fill times showed no slowdown, so the
extra run was skipped).

## Upload and flush (2026-12-09 afternoon)

The upload/flush timing columns rule out #8 as the main remaining cause. On P99 frames, DS's
upload pass explains ~1 % of the excess, its flush 4-12 % and lock waits 8-12 %. A partial
node-table upload and a 1.5 ms upload cap were measured A/B and reverted (no frame-time change;
ds-log.md). Roughly 75-85 % of the spike frames' excess is outside DS's measured code.
