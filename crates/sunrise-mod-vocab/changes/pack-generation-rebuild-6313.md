Continue `ShaderPackState::generation` across renderer rebuilds (resource reload, device-loss
recovery), wrapping after `u32::MAX`, and point `RenderAssets::shader_pack_block_id` cache
guidance at `ShaderPackState::generation` (#6313).

Compare `ShaderPackState::generation` each frame (including across renderer rebuilds) and
re-read `shader_pack_block_id` caches when it changes.
