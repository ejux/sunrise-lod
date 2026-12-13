# Test chunk snapshots and saved-chunk readers with `FakeHost`

Adds public test-only fakes under `mod_api::testing` for the existing
`ChunkSnapshot` and `SavedChunkReader` backends:

- `FakeChunkSnapshot`: builder producing an immutable `ChunkSnapshot` with
  configurable position, vertical section range, block states, biomes, light,
  and heightmaps.
- `FakeLevel::set_loaded_chunk`, `FakeLevel::unload_chunk`, and
  `FakeLevel::set_saved_chunk`, wired through `LevelChunksBackend` on
  `FakeHost` so `LevelRef::chunk_ref`, `ChunkRef::snapshot`, and
  `LevelRef::saved_chunk_reader` work in unit tests.
- `FakeRegistries::block_state` and `KeysBackend::block_key_id` on `FakeHost`
  so tests can build host-local `BlockState` values and resolve
  `BlockKey::id(&host)` in a closed-world table (returning `None` for any slot
  not registered on that fake, without touching process-global registries).
