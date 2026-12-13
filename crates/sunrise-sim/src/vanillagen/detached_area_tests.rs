//! `VanillaTerrain::detached_area` against the chunk streamer's own steps
//! (`ChunkGenerator::proto`, `decorate_with_outer`, `finish`) on the same seed.
use super::*;
use std::collections::HashMap;

/// The 4x4 area the tests generate: forest on seed 12345 (found by scanning origins), trees on every edge.
const ORIGIN: [i32; 2] = [-480, 160];
const SIZE: [usize; 2] = [4, 4];

struct Fixture {
    terrain: VanillaTerrain,
    tables: crate::light::LightTables,
    registry: &'static BlockRegistry,
}

fn fixture() -> Fixture {
    let root = std::path::PathBuf::from(
        std::env::var_os("SUNRISE_TEST_RESOURCES").expect("prepared resources"),
    );
    let assets = crate::assets::Assets::load(&root).expect("assets");
    let biomes = Biomes::load(&sunrise_assets::resource_source::ResourceRoot::directory(
        root.clone(),
    ))
    .expect("biomes");
    let item_data = crate::test_resources::item_data(
        &root,
        sunrise_world::native_load_context::DataLoadOrigin::ServerDataLoad,
    )
    .expect("item data");
    let terrain = VanillaTerrain::new(
        TerrainResources {
            data: None,
            dir: &root.join("worldgen"),
            registry: assets.registry,
            biomes: &biomes,
            item_data: &item_data,
        },
        12345,
    )
    .expect("terrain");
    let facts = crate::blocks::BlockFacts::load(&root, assets.registry).expect("block facts");
    let tables = crate::light::LightTables::load(&root, assets.registry, &facts).expect("light");
    Fixture {
        terrain,
        tables,
        registry: assets.registry,
    }
}

fn area_chunks() -> impl Iterator<Item = (i32, i32)> {
    (0..SIZE[1] as i32).flat_map(|dz| {
        (0..SIZE[0] as i32).map(move |dx| (ORIGIN[0] + dx, ORIGIN[1] + dz))
    })
}

/// What the streamer makes of the area when it decorates the chunks within `decorate` of it
/// (x outer, z inner) from proto chunks within `decorate + 1`, each decoration reading the
/// decorated chunks 2..=8 away as resident light views. Finished columns of the area, lit
/// against their decorated neighbours.
fn streamer_reference(fx: &Fixture, decorate: i32) -> HashMap<(i32, i32), Chunk> {
    let terrain = &fx.terrain;
    let mut worker = terrain.new_worker();
    let pad = decorate + 1;
    let [x0, z0] = ORIGIN;
    let (x1, z1) = (x0 + SIZE[0] as i32 - 1, z0 + SIZE[1] as i32 - 1);
    let mut protos: HashMap<(i32, i32), Proto> = HashMap::new();
    for z in z0 - pad..=z1 + pad {
        for x in x0 - pad..=x1 + pad {
            protos.insert((x, z), terrain.proto(&mut worker, x, z).expect("proto"));
        }
    }
    let mut views: HashMap<(i32, i32), Arc<Chunk>> = HashMap::new();
    for x in x0 - decorate..=x1 + decorate {
        for z in z0 - decorate..=z1 + decorate {
            let keys: [(i32, i32); 9] =
                std::array::from_fn(|i| (x + i as i32 % 3 - 1, z + i as i32 / 3 - 1));
            let mut region: [Proto; 9] =
                std::array::from_fn(|i| protos.remove(&keys[i]).expect("window proto"));
            let outer: Vec<Arc<Chunk>> = views
                .iter()
                .filter(|((vx, vz), _)| {
                    let d = (vx - x).abs().max((vz - z).abs());
                    (2..=8).contains(&d)
                })
                .map(|(_, view)| view.clone())
                .collect();
            terrain.decorate_with_outer(&mut worker, &mut region, &outer);
            for (key, proto) in keys.into_iter().zip(region) {
                protos.insert(key, proto);
            }
            // Its light view changes with every write a later neighbour makes.
            for key in keys {
                if views.contains_key(&key) || key == (x, z) {
                    let view = terrain.light_view(&protos[&key]).expect("decorated view");
                    views.insert(key, Arc::new(view));
                }
            }
        }
    }
    // Light views of every window chunk first: finishing an area chunk consumes its proto.
    let mut all_views: HashMap<(i32, i32), Chunk> = HashMap::new();
    for (x, z) in area_chunks() {
        for i in 0..9 {
            let key = (x + i as i32 % 3 - 1, z + i as i32 / 3 - 1);
            all_views
                .entry(key)
                .or_insert_with(|| terrain.light_view(&protos[&key]).expect("view"));
        }
    }
    let mut out = HashMap::new();
    for (x, z) in area_chunks() {
        let neighbours: [Option<Chunk>; 9] = std::array::from_fn(|i| {
            let key = (x + i as i32 % 3 - 1, z + i as i32 / 3 - 1);
            (i != 4).then(|| all_views[&key].clone())
        });
        let mut chunk = terrain.finish(protos.remove(&(x, z)).expect("area proto"));
        let unlit = chunk.clone();
        let grid: [[Option<&Chunk>; 3]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let i = r * 3 + c;
                if i == 4 {
                    Some(&unlit)
                } else {
                    neighbours[i].as_ref()
                }
            })
        });
        let lights = crate::light::light_chunk(&grid, &fx.tables, true);
        crate::light::apply_lighting(&mut chunk, lights);
        out.insert((x, z), chunk);
    }
    out
}

fn area(fx: &Fixture, stage: mod_api::GenerationStage) -> HashMap<(i32, i32), Chunk> {
    let mut worker = fx.terrain.new_worker();
    let (chunks, lit) = fx
        .terrain
        .detached_area(&mut worker, ORIGIN, SIZE, stage, &fx.tables, true)
        .expect("detached area");
    assert_eq!(lit, stage == mod_api::GenerationStage::Light);
    assert_eq!(chunks.len(), SIZE[0] * SIZE[1]);
    area_chunks().zip(chunks).collect()
}

/// Blocks that differ between two columns of the same chunk, as `(x, y, z)` local.
fn block_diffs(a: &Chunk, b: &Chunk) -> Vec<(i32, i32, i32)> {
    let mut out = Vec::new();
    for y in a.min_y()..a.max_y() {
        for z in 0..16 {
            for x in 0..16 {
                if a.get(x, y, z) != b.get(x, y, z) {
                    out.push((x, y, z));
                }
            }
        }
    }
    out
}

fn is_tree(fx: &Fixture, id: u32) -> bool {
    let name = &fx.registry.state(BlockStateId(id)).expect("state").name;
    name.ends_with("_log") || name.ends_with("_leaves")
}

/// The proto chunks generated per kept chunk: nine for each `detached_chunk`, the area and two
/// rings once for `detached_area` (`GeneratorWorker::stage_timings().chunks` counts every
/// `generate_proto_stage`).
#[test]
#[ignore = "daily"]
fn detached_area_generates_each_window_chunk_once() {
    let fx = fixture();
    let kept = (SIZE[0] * SIZE[1]) as u64;
    for stage in [
        mod_api::GenerationStage::Features,
        mod_api::GenerationStage::Light,
    ] {
        let mut worker = fx.terrain.new_worker();
        for (x, z) in area_chunks() {
            fx.terrain
                .detached_chunk(&mut worker, [x, z], stage, &fx.tables, true)
                .expect("detached chunk");
        }
        let per_chunk = worker.stage_timings().chunks;
        let mut worker = fx.terrain.new_worker();
        fx.terrain
            .detached_area(&mut worker, ORIGIN, SIZE, stage, &fx.tables, true)
            .expect("detached area");
        let shared = worker.stage_timings().chunks;
        let window = ((SIZE[0] + 4) * (SIZE[1] + 4)) as u64;
        eprintln!(
            "{stage:?}: per chunk {per_chunk} protos for {kept} kept, area {shared} ({:.2} / {:.2} per kept)",
            per_chunk as f64 / kept as f64,
            shared as f64 / kept as f64
        );
        assert_eq!(per_chunk, 9 * kept);
        assert_eq!(shared, window);
    }
    // Below Features nothing is shared: one proto chunk per kept chunk.
    let mut worker = fx.terrain.new_worker();
    fx.terrain
        .detached_area(
            &mut worker,
            ORIGIN,
            SIZE,
            mod_api::GenerationStage::Carvers,
            &fx.tables,
            true,
        )
        .expect("carvers area");
    assert_eq!(worker.stage_timings().chunks, kept);
}

/// Every chunk of the area is block-, biome- and light-identical to the streamer's own steps
/// over the same window and decoration order, trees across inner borders and the area's edge
/// included; `detached_chunk` (the centre's own features only) loses the trees its neighbours
/// grow into it.
#[test]
#[ignore = "daily"]
fn detached_area_matches_the_streamer_steps_across_chunk_borders() {
    let fx = fixture();
    let reference = streamer_reference(&fx, 1);
    let features = area(&fx, mod_api::GenerationStage::Features);
    let light = area(&fx, mod_api::GenerationStage::Light);
    let mut worker = fx.terrain.new_worker();
    let (mut inner_trees, mut edge_trees) = (0usize, 0usize);
    for (x, z) in area_chunks() {
        let expected = &reference[&(x, z)];
        for got in [&features[&(x, z)], &light[&(x, z)]] {
            assert_eq!(
                block_diffs(expected, got),
                Vec::new(),
                "chunk {x} {z} blocks"
            );
            for y in (expected.min_y()..expected.max_y()).step_by(4) {
                for bz in (0..16).step_by(4) {
                    for bx in (0..16).step_by(4) {
                        assert_eq!(
                            got.biome(bx, y, bz),
                            expected.biome(bx, y, bz),
                            "chunk {x} {z} biome at {bx} {y} {bz}"
                        );
                    }
                }
            }
        }
        let lit = &light[&(x, z)];
        assert!(lit.lit);
        for y in expected.min_y()..expected.max_y() {
            for bz in 0..16 {
                for bx in 0..16 {
                    assert_eq!(
                        lit.light(bx, y, bz),
                        expected.light(bx, y, bz),
                        "chunk {x} {z} light at {bx} {y} {bz}"
                    );
                }
            }
        }
        // What the per-chunk path misses: features the neighbours place into this chunk.
        let (single, _) = fx
            .terrain
            .detached_chunk(
                &mut worker,
                [x, z],
                mod_api::GenerationStage::Features,
                &fx.tables,
                true,
            )
            .expect("detached chunk");
        let trees = block_diffs(expected, &single)
            .into_iter()
            .filter(|&(bx, y, bz)| is_tree(&fx, expected.get(bx, y, bz)))
            .count();
        let edge = x == ORIGIN[0]
            || z == ORIGIN[1]
            || x == ORIGIN[0] + SIZE[0] as i32 - 1
            || z == ORIGIN[1] + SIZE[1] as i32 - 1;
        if edge {
            edge_trees += trees;
        } else {
            inner_trees += trees;
        }
    }
    eprintln!(
        "tree blocks from neighbours the per-chunk path drops: inner chunks {inner_trees}, edge chunks {edge_trees}"
    );
    assert!(inner_trees > 0, "the area has trees across inner borders");
    assert!(edge_trees > 0, "the area has trees across its edge chunks");
}

/// Decoration is order dependent, so a streamer that also decorated chunks further out first
/// (here: two more rings, in its own x-outer order) can grow the area differently. Measured,
/// not asserted: the write-up quotes it.
#[test]
#[ignore = "daily"]
fn detached_area_against_a_wider_streamer_window() {
    let fx = fixture();
    let wider = streamer_reference(&fx, 3);
    let features = area(&fx, mod_api::GenerationStage::Features);
    let mut differing = 0usize;
    let mut chunks = 0usize;
    for (x, z) in area_chunks() {
        let diffs = block_diffs(&wider[&(x, z)], &features[&(x, z)]).len();
        differing += diffs;
        chunks += usize::from(diffs > 0);
    }
    eprintln!(
        "wider window: {differing} differing blocks in {chunks} of {} chunks",
        SIZE[0] * SIZE[1]
    );
}
