//! Feeds a server's BlueMap (`bluemap`) into the far terrain on a remote server: the desired LOD
//! sections around the camera are built as 2D columns from the map's tiles, turned into octree
//! sections (`octree::lod_section_to_octree`) and handed to the ingest actor, which stores each
//! only where nothing else holds its position (`OctreeIngestStore::put_bluemap_section`), so
//! real, generated, saved and synced terrain always wins. Meshing and drawing are the existing
//! pipeline's.
//!
//! Runs only on a remote server whose map the player named (`bluemap::SERVERS_FILE`) or, with
//! "Find Server BlueMap" on, one found at a likely address. Not on a server running Distant
//! Sunrises' own sync (its sections are real terrain), and never in single player.

use crate::bluemap::{self, BlueMap, Found, Palette};
use crate::config::{DhConfig, KEY_BLUEMAP_AUTO_DETECT, MOD_ID, setting_key};
use crate::lod::{DimensionLodStore, SectionPos};
use crate::octree::{MAX_OCTREE_DETAIL, OctreeSection, lod_section_to_octree};
use mod_api::ClientHost;
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// The plan is made again once the camera moved this far.
const REPLAN_STEP: f64 = 64.0;
/// Sections waiting for a tile are looked at again this often (a tile that never came: the
/// server went down, or it was out of reach).
const RETRY_WAITING: Duration = Duration::from_secs(5);
/// Pause after each section handed over, so the actor's control queue never floods.
const SECTION_GAP: Duration = Duration::from_millis(15);
/// Set (to anything) to feed on a server running Distant Sunrises' sync too. For tests only.
const WITH_SYNC_ENV: &str = "DS_BLUEMAP_WITH_SYNC";

/// The 2D sections (at most octree detail) a desired leaf covers.
pub fn octree_sized(leaf: SectionPos) -> Vec<SectionPos> {
    if leaf.detail <= MAX_OCTREE_DETAIL {
        return vec![leaf];
    }
    let shift = leaf.detail - MAX_OCTREE_DETAIL;
    let n = 1i32 << shift;
    let mut out = Vec::with_capacity((n * n) as usize);
    for z in 0..n {
        for x in 0..n {
            out.push(SectionPos::new(
                MAX_OCTREE_DETAIL,
                (leaf.x << shift) + x,
                (leaf.z << shift) + z,
            ));
        }
    }
    out
}

/// Whether all of `pos` lies within `blocks` of the camera horizontally (vanilla draws there).
fn inside(pos: SectionPos, cam: [f64; 2], blocks: f64) -> bool {
    let (x0, z0) = pos.block_origin();
    let span = f64::from(pos.block_span());
    let far_x = (cam[0] - f64::from(x0))
        .abs()
        .max((f64::from(x0) + span - cam[0]).abs());
    let far_z = (cam[1] - f64::from(z0))
        .abs()
        .max((f64::from(z0) + span - cam[1]).abs());
    far_x.max(far_z) < blocks
}

/// The sections to build around the camera, nearest first, leaving out those vanilla covers.
pub fn wanted_sections(cam: [f64; 2], cfg: DhConfig, vanilla_rd: u32) -> Vec<SectionPos> {
    let vanilla = f64::from(vanilla_rd.saturating_sub(1)) * 16.0;
    let mut out: Vec<SectionPos> = DimensionLodStore::desired_sections_coarse_to_fine_with_vanilla(
        cam[0], cam[1], cfg, vanilla_rd,
    )
    .into_iter()
    .flat_map(octree_sized)
    .filter(|&p| !inside(p, cam, vanilla))
    .collect();
    out.sort_by(|a, b| {
        a.min_horizontal_distance(cam[0], cam[1])
            .total_cmp(&b.min_horizontal_distance(cam[0], cam[1]))
            .then(a.cmp(b))
    });
    out.dedup();
    out
}

/// Block and biome ids of each palette candidate, in this session's mapping.
struct Ids {
    blocks: Vec<u32>,
    biomes: Vec<u16>,
}

/// A built 2D section as octree sections, each voxel the nearest candidate's block and biome.
pub fn to_octree(
    lod: &crate::lod::LodSection,
    palette: &Palette,
    ids: impl Fn(usize) -> (u32, u16),
) -> Vec<OctreeSection> {
    lod_section_to_octree(lod, &mut |kind| ids(palette.nearest(kind.rgb)))
}

#[derive(Default)]
struct Work {
    wanted: Vec<SectionPos>,
    done: HashSet<SectionPos>,
    waiting: HashSet<SectionPos>,
    stop: bool,
}

struct Shared {
    work: Mutex<Work>,
    wake: Condvar,
}

/// One server level's feed.
struct Feed {
    key: (String, String),
    map: Option<Arc<BlueMap>>,
    shared: Arc<Shared>,
    planned_at: Option<[f64; 2]>,
    retried_at: Instant,
}

impl Drop for Feed {
    fn drop(&mut self) {
        self.shared.work.lock().unwrap().stop = true;
        self.shared.wake.notify_all();
    }
}

static FEED: Mutex<Option<Feed>> = Mutex::new(None);

/// Stops the feed (world left, level changed): its builder thread and downloads end.
pub fn reset() {
    FEED.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// The folder a server's tiles are cached in.
pub fn cache_dir(instance: &Path, address: &str) -> std::path::PathBuf {
    instance
        .join("distant_sunrises")
        .join("bluemap")
        .join(bluemap::server_folder(address))
}

/// Once a client tick: starts, follows and stops the feed for the level in view.
pub fn tick(
    host: &dyn ClientHost,
    dim: &str,
    camera: Option<[f64; 3]>,
    cfg: DhConfig,
    vanilla_rd: u32,
) {
    let server = host.client_session().client_server();
    let address = server
        .filter(|s| !s.integrated_local)
        .and_then(|s| s.address)
        .map(str::to_owned);
    // `DS_BLUEMAP_WITH_SYNC` (testing only): feed even on a Distant Sunrises server, the only
    // remote kind a local Sunrise server can be for a client running DS (tools/ds_bluemap_shots.py).
    let synced = host.has_channel(&crate::network::octree_sync::octree_sync_channel_id())
        && std::env::var_os(WITH_SYNC_ENV).is_none();
    let (Some(address), Some(camera)) = (address, camera) else {
        reset();
        return;
    };
    if !host.on(MOD_ID) || !cfg.enabled || synced {
        reset();
        return;
    }
    let mut guard = FEED.lock().unwrap_or_else(|e| e.into_inner());
    let key = (address.clone(), dim.to_owned());
    if guard.as_ref().is_none_or(|f| f.key != key) {
        guard.take();
        *guard = Some(start(host, key, cfg));
    }
    let Some(feed) = guard.as_mut() else { return };
    let Some(map) = feed.map.clone() else { return };
    map.set_center(camera[0].floor() as i32, camera[2].floor() as i32);
    let cam = [camera[0], camera[2]];
    let changed = map.take_changed();
    let replan = feed
        .planned_at
        .is_none_or(|p| (p[0] - cam[0]).abs().max((p[1] - cam[1]).abs()) >= REPLAN_STEP);
    let retry = feed.retried_at.elapsed() >= RETRY_WAITING;
    if changed.is_empty() && !replan && !retry {
        return;
    }
    let wanted = replan.then(|| wanted_sections(cam, cfg, vanilla_rd));
    let mut work = feed.shared.work.lock().unwrap();
    for area in &changed {
        let touches = |p: &SectionPos| {
            let (x0, z0) = p.block_origin();
            let span = p.block_span();
            x0 < area[2] && x0 + span > area[0] && z0 < area[3] && z0 + span > area[1]
        };
        work.done.retain(|p| !touches(p));
        work.waiting.retain(|p| !touches(p));
    }
    if retry {
        work.waiting.clear();
        feed.retried_at = Instant::now();
    }
    if let Some(wanted) = wanted {
        feed.planned_at = Some(cam);
        let keep: HashSet<SectionPos> = wanted.iter().copied().collect();
        // Out of the plan: built again if it comes back (the actor may have evicted it).
        work.done.retain(|p| keep.contains(p));
        work.wanted = wanted;
    }
    drop(work);
    feed.shared.wake.notify_all();
}

fn start(host: &dyn ClientHost, key: (String, String), cfg: DhConfig) -> Feed {
    let shared = Arc::new(Shared {
        work: Mutex::default(),
        wake: Condvar::new(),
    });
    let mut feed = Feed {
        key: key.clone(),
        map: None,
        shared: shared.clone(),
        planned_at: None,
        retried_at: Instant::now(),
    };
    let (address, dim) = key;
    let settings = match std::fs::read_to_string(host.config_dir().join(bluemap::SERVERS_FILE)) {
        Ok(text) => bluemap::Settings::parse(&text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => bluemap::Settings::default(),
        Err(e) => {
            log::warn!(
                "distantsunrises: {}: {e}; no BlueMap is named",
                bluemap::SERVERS_FILE
            );
            bluemap::Settings::default()
        }
    };
    let auto_detect = setting_key(KEY_BLUEMAP_AUTO_DETECT)
        .and_then(|k| host.setting_bool(k).ok())
        .unwrap_or(false);
    let dir = cache_dir(&host.instance_dir(), &address);
    let Some(source) =
        bluemap::detect::source(&settings, auto_detect, &address, &dir, SystemTime::now())
    else {
        return feed;
    };
    let radius_chunks = if settings.radius_chunks == 0 {
        cfg.render_distance_chunks
    } else {
        settings.radius_chunks
    };
    log::info!("distantsunrises: far terrain also draws {dim} from the server's BlueMap");
    let map = Arc::new(BlueMap::new(source, &dim, dir, radius_chunks as i32 * 16));
    map.start();
    let palette = map.palette();
    let names: Vec<&str> = palette.candidates.iter().map(|c| c.block).collect();
    let biomes: Vec<&str> = palette.candidates.iter().map(|c| c.biome).collect();
    let (blocks, biomes) = crate::pipeline::mapper_ids(host, &names, &biomes);
    let ids = Ids { blocks, biomes };
    let worker_map = map.clone();
    let spawned = std::thread::Builder::new()
        .name("ds-bluemap-build".into())
        .spawn(move || build(&shared, &worker_map, &dim, &ids));
    if let Err(e) = spawned {
        log::warn!("distantsunrises: BlueMap builder: {e}");
        return feed;
    }
    feed.map = Some(map);
    feed
}

/// The builder thread: the nearest wanted section not built yet, from the map's tiles, to the
/// ingest actor.
fn build(shared: &Shared, map: &BlueMap, dim: &str, ids: &Ids) {
    loop {
        let pos = {
            let mut work = shared.work.lock().unwrap();
            loop {
                if work.stop {
                    return;
                }
                let next = work
                    .wanted
                    .iter()
                    .copied()
                    .find(|p| !work.done.contains(p) && !work.waiting.contains(p));
                if let Some(pos) = next {
                    break pos;
                }
                work = shared
                    .wake
                    .wait_timeout(work, Duration::from_secs(1))
                    .unwrap()
                    .0;
            }
        };
        let found = map.section(pos);
        let mut work = shared.work.lock().unwrap();
        match found {
            Found::Ready(lod) => {
                work.done.insert(pos);
                drop(work);
                let sections = to_octree(&lod, map.palette(), |i| {
                    (
                        ids.blocks.get(i).copied().unwrap_or(0),
                        ids.biomes.get(i).copied().unwrap_or(0),
                    )
                });
                crate::pipeline::submit_bluemap_sections(dim, sections);
                std::thread::sleep(SECTION_GAP);
            }
            Found::Waiting => {
                work.waiting.insert(pos);
            }
            Found::Absent => {
                work.done.insert(pos);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bluemap::{Lowres, Pixel, encode_tile, tile_file};

    #[test]
    fn far_leaves_split_into_octree_sized_sections() {
        assert_eq!(
            octree_sized(SectionPos::new(2, 3, -1)),
            [SectionPos::new(2, 3, -1)]
        );
        let d6 = octree_sized(SectionPos::new(6, -1, 0));
        assert_eq!(d6.len(), 16);
        assert!(d6.contains(&SectionPos::new(4, -4, 0)));
        assert!(d6.contains(&SectionPos::new(4, -1, 3)));
        // They cover the leaf exactly.
        let span: i32 = d6.iter().map(|p| p.block_span()).sum::<i32>() / 4;
        assert_eq!(span, SectionPos::new(6, 0, 0).block_span());
    }

    #[test]
    fn the_plan_skips_vanilla_and_starts_near() {
        let cfg = DhConfig::default();
        let wanted = wanted_sections([0.0, 0.0], cfg, 12);
        assert!(!wanted.is_empty());
        assert!(wanted.iter().all(|p| p.detail <= MAX_OCTREE_DETAIL));
        assert!(wanted.iter().all(|p| !inside(*p, [0.0, 0.0], 11.0 * 16.0)));
        let d = |p: &SectionPos| p.min_horizontal_distance(0.0, 0.0);
        assert!(wanted.windows(2).all(|w| d(&w[0]) <= d(&w[1])));
        // Reaches DS's render distance.
        let far = wanted.iter().map(d).fold(0.0, f64::max);
        assert!(far + 4096.0 >= cfg.render_distance_blocks() as f64);
    }

    /// A synthetic tile becomes octree voxels: grass-green on top at the tile's height, sky-lit
    /// air over it, water over a floor where the tile is ocean-blue.
    #[test]
    fn tiles_become_octree_voxels() {
        let lowres = Lowres {
            tile: [32, 32],
            factor: 5,
            levels: 3,
        };
        let dir = std::env::temp_dir().join(format!("ds-bluemap-feed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("settings.json"),
            br#"{"maps":["world"],"mapDataRoot":"maps"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("world.json"), br#"{"lowres":{}}"#).unwrap();
        let file = tile_file(&dir, "world", (1, 0, 0)).with_extension("png");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        // West half plains grass at y 70, east half sea at y 62, in the colours DS draws them.
        let reference = Palette::new();
        let argb = |block: &str| {
            let c = reference
                .candidates
                .iter()
                .find(|c| c.block == block && c.biome == "minecraft:plains")
                .unwrap();
            u32::from_be_bytes([255, c.rgb[0], c.rgb[1], c.rgb[2]])
        };
        let (grass, sea) = (argb("minecraft:grass_block"), argb("minecraft:water"));
        let tile = encode_tile(&lowres, |x, _| Pixel {
            color: if x < 16 { grass } else { sea },
            height: if x < 16 { 70 } else { 62 },
            block_light: 0,
        });
        std::fs::write(file, tile).unwrap();
        let map = BlueMap::new(
            bluemap::detect::Source::Url {
                url: "http://127.0.0.1:1".into(),
                maps: Vec::new(),
            },
            "minecraft:overworld",
            dir.clone(),
            256,
        );
        let Found::Ready(lod) = map.section(SectionPos::new(0, 0, 0)) else {
            panic!("cached tile")
        };
        let palette = map.palette();
        let sections = to_octree(&lod, palette, |i| (i as u32 + 1, i as u16));
        let voxel = |x: usize, y: i32, z: usize| {
            let s = sections
                .iter()
                .find(|s| s.pos.x == 0 && s.pos.z == 0 && s.pos.y == y.div_euclid(32))?;
            Some(s.get(x, y.rem_euclid(32) as usize, z))
        };
        let candidate = |v: crate::octree::Voxel| &palette.candidates[v.block_id() as usize - 1];
        let grass = voxel(3, 70, 3).unwrap();
        assert_eq!(candidate(grass).block, "minecraft:grass_block");
        assert_eq!(grass.biome_id() as u32 + 1, grass.block_id());
        assert_eq!(
            voxel(3, 71, 3),
            Some(crate::octree::Voxel::air_with_light(15, 0))
        );
        assert!(candidate(voxel(20, 62, 3).unwrap()).water);
        assert_eq!(
            candidate(voxel(20, 58, 3).unwrap()).block,
            bluemap::WATER_FLOOR
        );
        // Rows past the tile (z >= 32) have nothing cached and no player: empty.
        assert!(voxel(3, 70, 40).is_none_or(|v| v.is_air()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
