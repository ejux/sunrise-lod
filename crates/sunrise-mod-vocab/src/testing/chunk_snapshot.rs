//! Builder for test [`ChunkSnapshot`] values without engine chunk storage.
use crate::world::chunk_snapshot::ChunkSnapshotBackend;
use crate::{BiomeKey, BlockState, ChunkSnapshot, Heightmap};
use std::collections::HashMap;
use std::sync::Arc;

// no wire: in-process testing harness builder, not a mod boundary payload.
/// Builder for a test [`ChunkSnapshot`] with configurable position, vertical range, heightmaps,
/// block states, biomes, and light.
#[derive(Clone, Debug)]
pub struct FakeChunkSnapshot {
    pos: [i32; 2],
    min_y: i32,
    section_count: usize,
    has_light: bool,
    default_block: BlockState,
    blocks: HashMap<(u8, i32, u8), BlockState>,
    filled_ranges: Vec<(i32, i32, BlockState)>,
    default_light: (u8, u8),
    light: HashMap<(u8, i32, u8), (u8, u8)>,
    light_ranges: Vec<(i32, i32, (u8, u8))>,
    biomes: Vec<BiomeKey>,
    default_biome: u32,
    heightmaps: Vec<(Heightmap, u8, u8, i32)>,
    default_heightmaps: Vec<(Heightmap, i32)>,
}

impl FakeChunkSnapshot {
    /// Starts a snapshot for chunk `pos` spanning `section_count` vertical 16-block sections from
    /// `min_y`, filled with `default_block`, `minecraft:plains` biome, and sky light 15.
    pub fn new(pos: [i32; 2], min_y: i32, section_count: usize, default_block: BlockState) -> Self {
        let plains = BiomeKey::parse("minecraft:plains").expect("valid vanilla biome key");
        Self {
            pos,
            min_y,
            section_count,
            has_light: true,
            default_block,
            blocks: HashMap::new(),
            filled_ranges: Vec::new(),
            default_light: (15, 0),
            light: HashMap::new(),
            light_ranges: Vec::new(),
            biomes: vec![plains],
            default_biome: 0,
            heightmaps: Vec::new(),
            default_heightmaps: Vec::new(),
        }
    }

    /// Sets whether [`ChunkSnapshot::has_light`] reports computed lighting for this snapshot.
    pub fn with_has_light(mut self, has_light: bool) -> Self {
        self.has_light = has_light;
        self
    }

    /// Fills every column across `y_min..=y_max_inclusive` with `state`.
    pub fn fill_y_range(mut self, y_min: i32, y_max_inclusive: i32, state: BlockState) -> Self {
        self.filled_ranges.push((y_min, y_max_inclusive, state));
        self
    }

    /// Sets a single block at chunk-local `(lx, y, lz)` to `state`.
    pub fn set_block(mut self, lx: u8, y: i32, lz: u8, state: BlockState) -> Self {
        self.blocks.insert((lx, y, lz), state);
        self
    }

    /// Sets the fallback `(sky, block)` light returned outside explicit overrides.
    pub fn with_default_light(mut self, sky: u8, block: u8) -> Self {
        self.default_light = (sky, block);
        self
    }

    /// Sets `(sky, block)` light for every column across `y_min..=y_max_inclusive`.
    pub fn fill_light_y_range(
        mut self,
        y_min: i32,
        y_max_inclusive: i32,
        sky: u8,
        block: u8,
    ) -> Self {
        self.light_ranges
            .push((y_min, y_max_inclusive, (sky, block)));
        self
    }

    /// Sets `(sky, block)` light at chunk-local `(lx, y, lz)`.
    pub fn set_light(mut self, lx: u8, y: i32, lz: u8, sky: u8, block: u8) -> Self {
        self.light.insert((lx, y, lz), (sky, block));
        self
    }

    /// Sets the uniform biome returned for every quart in this snapshot.
    pub fn with_biome(mut self, biome: BiomeKey) -> Self {
        if let Some(idx) = self.biomes.iter().position(|b| b == &biome) {
            self.default_biome = idx as u32;
        } else {
            self.default_biome = self.biomes.len() as u32;
            self.biomes.push(biome);
        }
        self
    }

    /// Sets a uniform heightmap value for `kind` across all 16x16 columns.
    pub fn with_heightmap(mut self, kind: Heightmap, y: i32) -> Self {
        self.default_heightmaps.push((kind, y));
        self
    }

    /// Sets the heightmap value for `kind` at chunk-local `(lx, lz)`.
    pub fn set_heightmap(mut self, kind: Heightmap, lx: u8, lz: u8, y: i32) -> Self {
        self.heightmaps.push((kind, lx, lz, y));
        self
    }

    /// Finalizes this builder into an immutable [`ChunkSnapshot`].
    pub fn build(self) -> ChunkSnapshot {
        ChunkSnapshot::from_backend(Arc::new(self))
    }

    fn in_bounds(&self, lx: u8, y: i32, lz: u8) -> bool {
        let max_y = self.min_y + (self.section_count as i32) * 16;
        lx < 16 && lz < 16 && y >= self.min_y && y < max_y
    }
}

impl ChunkSnapshotBackend for FakeChunkSnapshot {
    fn pos(&self) -> [i32; 2] {
        self.pos
    }

    fn min_y(&self) -> i32 {
        self.min_y
    }

    fn height(&self) -> i32 {
        (self.section_count as i32) * 16
    }

    fn section_count(&self) -> usize {
        self.section_count
    }

    fn has_light(&self) -> bool {
        self.has_light
    }

    fn heightmap(&self, kind: Heightmap, lx: u8, lz: u8) -> Option<i32> {
        if lx >= 16 || lz >= 16 {
            return None;
        }
        self.heightmaps
            .iter()
            .rev()
            .find_map(|&(k, x, z, y)| (k == kind && x == lx && z == lz).then_some(y))
            .or_else(|| {
                self.default_heightmaps
                    .iter()
                    .rev()
                    .find_map(|&(k, y)| (k == kind).then_some(y))
            })
            .or(Some(self.min_y))
    }

    fn block_state(&self, lx: u8, y: i32, lz: u8) -> Option<BlockState> {
        if !self.in_bounds(lx, y, lz) {
            return None;
        }
        if let Some(&state) = self.blocks.get(&(lx, y, lz)) {
            return Some(state);
        }
        for &(y0, y1, state) in self.filled_ranges.iter().rev() {
            if y >= y0 && y <= y1 {
                return Some(state);
            }
        }
        Some(self.default_block)
    }

    fn light(&self, lx: u8, y: i32, lz: u8) -> Option<(u8, u8)> {
        if !self.in_bounds(lx, y, lz) {
            return None;
        }
        if let Some(&value) = self.light.get(&(lx, y, lz)) {
            return Some(value);
        }
        for &(y0, y1, value) in self.light_ranges.iter().rev() {
            if y >= y0 && y <= y1 {
                return Some(value);
            }
        }
        Some(self.default_light)
    }

    fn biome(&self, lx: u8, y: i32, lz: u8) -> Option<u32> {
        self.in_bounds(lx, y, lz).then_some(self.default_biome)
    }

    fn biome_key(&self, biome_index: u32) -> Option<&BiomeKey> {
        self.biomes.get(biome_index as usize)
    }

    fn section_y(&self, section_index: usize) -> i32 {
        (self.min_y >> 4) + section_index as i32
    }

    fn section_is_empty(&self, _section_index: usize) -> bool {
        false
    }

    fn section_uniform_block(&self, _section_index: usize) -> Option<BlockState> {
        None
    }

    fn section_uniform_light(&self, _section_index: usize) -> Option<(u8, u8)> {
        None
    }

    fn section_uniform_biome(&self, _section_index: usize) -> Option<u32> {
        Some(self.default_biome)
    }

    fn section_block_state(
        &self,
        section_index: usize,
        lx: u8,
        ly: u8,
        lz: u8,
    ) -> Option<BlockState> {
        let y = self.min_y + (section_index as i32) * 16 + i32::from(ly);
        self.block_state(lx, y, lz)
    }

    fn section_light(&self, section_index: usize, lx: u8, ly: u8, lz: u8) -> Option<(u8, u8)> {
        let y = self.min_y + (section_index as i32) * 16 + i32::from(ly);
        self.light(lx, y, lz)
    }

    fn section_biome_quart(&self, _section_index: usize, qx: u8, qy: u8, qz: u8) -> Option<u32> {
        (qx < 4 && qy < 4 && qz < 4).then_some(self.default_biome)
    }
}

#[cfg(test)]
mod tests {
    use super::FakeChunkSnapshot;
    use crate::testing::FakeHost;
    use crate::{BiomeKey, Heightmap, SavedChunkError};

    #[test]
    fn fake_host_serves_loaded_and_saved_chunk_snapshots_and_block_ids() {
        let mut host = FakeHost::new();
        let level = host.level.level();
        let air = host.registries.block_state("minecraft:air");
        let stone = host.registries.block_state("minecraft:stone");
        assert_eq!(air.block().id(&host), Some("minecraft:air"));
        assert_eq!(stone.block().id(&host), Some("minecraft:stone"));

        let loaded = FakeChunkSnapshot::new([1, 2], 0, 8, air)
            .fill_y_range(0, 64, stone)
            .with_biome(BiomeKey::parse("minecraft:desert").unwrap())
            .with_heightmap(Heightmap::WorldSurface, 65)
            .with_default_light(0, 0)
            .fill_light_y_range(65, 127, 14, 3)
            .build();
        host.level.set_loaded_chunk([1, 2], loaded.clone());
        host.level.set_saved_chunk([3, -2], Ok(Some(loaded)));
        host.level
            .set_saved_chunk([4, -2], Err(SavedChunkError::Io("corrupt".to_owned())));

        let chunk = level.chunk_ref(&host, [1, 2]).unwrap();
        let snap = chunk.snapshot(&host).unwrap();
        assert_eq!(snap.block_state(0, 64, 0), Some(stone));
        assert_eq!(snap.block_state(0, 65, 0), Some(air));
        assert_eq!(snap.light(0, 65, 0), Some((14, 3)));
        assert_eq!(snap.heightmap(Heightmap::WorldSurface, 0, 0), Some(65));
        assert_eq!(
            snap.biome(0, 64, 0).map(|b| b.identifier().as_str()),
            Some("minecraft:desert")
        );

        assert!(host.level.unload_chunk([1, 2]).is_some());
        assert!(chunk.snapshot(&host).is_none());

        let reader = level.saved_chunk_reader(&host).unwrap();
        assert!(reader.read([3, -2]).unwrap().is_some());
        assert!(matches!(
            reader.read([4, -2]),
            Err(SavedChunkError::Io(ref msg)) if msg == "corrupt"
        ));
        assert!(reader.read([9, 9]).unwrap().is_none());
        assert_eq!(reader.region_chunks(0, -1).unwrap(), vec![[3, -2]]);
    }

    #[test]
    fn unregistered_block_key_slot_is_refused_by_fake_host() {
        use std::collections::BTreeMap;
        use sunrise_mod_runtime::block_definitions::BlockDefinition;

        crate::testing::with_parts_registration_probe(
            crate::Mods::default(),
            |_| (),
            |_, ()| {
                crate::parts::install_input(Default::default());
                let empty_props = BTreeMap::new();
                // `Names::complete` assigns slots alphabetically: dirt=0, stone=1.
                crate::content::registry_keys::resolve_block_keys(
                    ["minecraft:dirt", "minecraft:stone"],
                    |_| Ok(BlockDefinition::new(&[&empty_props], 0).unwrap()),
                )
                .unwrap();
                let scoped_stone =
                    crate::content::registry_keys::block_key("minecraft:stone").unwrap();
                assert_eq!(scoped_stone, crate::BlockKey(1));
                assert_eq!(
                    crate::content::registry_keys::block_id(scoped_stone),
                    Some("minecraft:stone")
                );

                // FakeHost only registers slot 0; slot 1 exists in the scoped registry, so a
                // global fallback would return Some("minecraft:stone") instead of None.
                let mut host = FakeHost::new();
                let dirt = host.registries.block_state("minecraft:dirt");
                assert_eq!(dirt.block(), crate::BlockKey(0));
                assert_eq!(dirt.block().id(&host), Some("minecraft:dirt"));
                assert_eq!(scoped_stone.id(&host), None);

                let empty = FakeHost::new();
                assert_eq!(dirt.block().id(&empty), None);
            },
        );
    }
}
