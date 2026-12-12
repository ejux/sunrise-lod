//! Greedy face-culled mesher: 32³ octree sections into Voxy-style 8-byte packed quads.

// ---------------------------------------------------------------------------------------------
// Voxy-style 8-byte packed quads for 32³ octree sections
// ---------------------------------------------------------------------------------------------

/// One 8-byte quad in the exact bit layout of Voxy's `quad_format.glsl` (64-bit path) read by
/// `quads3.vert`:
///
/// | bits  | field |
/// |-------|-------|
/// | 0-2   | face (`Face::id`: 0 `-Y`, 1 `+Y`, 2 `-Z`, 3 `+Z`, 4 `-X`, 5 `+X`) |
/// | 3-6   | `w - 1` (first tangent extent, 1..=16) |
/// | 7-10  | `h - 1` (second tangent extent, 1..=16) |
/// | 11-15 | local z of the quad's minimum voxel |
/// | 16-20 | local y |
/// | 21-25 | local x |
/// | 26-45 | model id (`extractStateId`, 20 bits): index into the baked model table; carries the
///           `dhMaterialId` / `mc_Entity` of its model-table record (`pipeline::model_words`) |
/// | 46-54 | biome id (`extractBiomeId`, 9 bits): biome tint row |
/// | 55-62 | light byte (`extractLightId`): `block_light << 4 | sky_light` |
///
/// Tangent axes (`RenderDataFactory.Mesher`): `±Y` faces `w` along X and `h` along Z; `±Z` faces
/// `w` along X and `h` along Y; `±X` faces `w` along Y and `h` along Z. The position is the
/// minimum voxel of the quad (not the face plane), so it always fits 5 bits; the face id selects
/// the side of the voxel the quad lies on. The extent limit of 16 is Voxy's
/// (`RenderDataFactory`: "length out of bounds" check, 4-bit fields).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedQuad(pub u64);

impl PackedQuad {
    /// Pack a quad; every field is masked to its width (`w`, `h` are clamped to `1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        x: u8,
        y: u8,
        z: u8,
        face: u8,
        w: u8,
        h: u8,
        model_id: u32,
        biome_id: u16,
        sky_light: u8,
        block_light: u8,
    ) -> Self {
        let w = if w == 0 {
            1
        } else if w > 16 {
            16
        } else {
            w
        };
        let h = if h == 0 {
            1
        } else if h > 16 {
            16
        } else {
            h
        };
        let light = ((block_light & 0xF) << 4) | (sky_light & 0xF);
        Self(
            (face as u64 & 0x7)
                | (((w - 1) as u64) << 3)
                | (((h - 1) as u64) << 7)
                | ((z as u64 & 0x1F) << 11)
                | ((y as u64 & 0x1F) << 16)
                | ((x as u64 & 0x1F) << 21)
                | ((model_id as u64 & 0xF_FFFF) << 26)
                | ((biome_id as u64 & 0x1FF) << 46)
                | ((light as u64) << 55),
        )
    }

    pub const fn face(self) -> u8 {
        (self.0 & 0x7) as u8
    }
    /// Width in voxels (`extractSize().x`).
    pub const fn width(self) -> u8 {
        ((self.0 >> 3) & 0xF) as u8 + 1
    }
    /// Height in voxels (`extractSize().y`).
    pub const fn height(self) -> u8 {
        ((self.0 >> 7) & 0xF) as u8 + 1
    }
    pub const fn z(self) -> u8 {
        ((self.0 >> 11) & 0x1F) as u8
    }
    pub const fn y(self) -> u8 {
        ((self.0 >> 16) & 0x1F) as u8
    }
    pub const fn x(self) -> u8 {
        ((self.0 >> 21) & 0x1F) as u8
    }
    pub const fn model_id(self) -> u32 {
        ((self.0 >> 26) & 0xF_FFFF) as u32
    }
    pub const fn biome_id(self) -> u16 {
        ((self.0 >> 46) & 0x1FF) as u16
    }
    /// Raw light byte, `block_light << 4 | sky_light`.
    pub const fn light(self) -> u8 {
        ((self.0 >> 55) & 0xFF) as u8
    }
    pub const fn sky_light(self) -> u8 {
        self.light() & 0xF
    }
    pub const fn block_light(self) -> u8 {
        self.light() >> 4
    }
    /// `quad == 0` is Voxy's empty-quad marker (`isQuadEmpty`).
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// Little-endian bytes as stored in the arena (read in GLSL as `uvec2`, low word first).
    pub const fn to_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }
}

/// Meshed 32³ section: opaque and translucent quads in separate slices (separate draw ranges, as
/// Voxy keeps translucents in their own buffer), plus the section-local AABB and counts that feed
/// the indirect draw command (`DrawIndexedIndirect`: `index_count = quads * 6`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SectionQuads {
    pub pos: crate::octree::OctreeSectionPos,
    pub opaque: Vec<PackedQuad>,
    pub translucent: Vec<PackedQuad>,
    /// Section-local minimum corner in voxels (`0..=32`); `[0; 3]` when empty.
    pub aabb_min: [u8; 3],
    /// Section-local maximum corner in voxels (`0..=32`).
    pub aabb_max: [u8; 3],
    pub revision: u64,
}

impl SectionQuads {
    pub fn opaque_count(&self) -> u32 {
        self.opaque.len() as u32
    }
    pub fn translucent_count(&self) -> u32 {
        self.translucent.len() as u32
    }
    pub fn quad_count(&self) -> u32 {
        self.opaque_count() + self.translucent_count()
    }
    pub fn is_empty(&self) -> bool {
        self.opaque.is_empty() && self.translucent.is_empty()
    }
    /// Indices a quad-index-buffer draw needs for the opaque / translucent ranges (6 per quad).
    pub fn index_counts(&self) -> (u32, u32) {
        (self.opaque_count() * 6, self.translucent_count() * 6)
    }
    /// World-space AABB in blocks (`pos.block_origin() + aabb * voxel_size`).
    pub fn world_aabb(&self) -> ([f64; 3], [f64; 3]) {
        let o = self.pos.block_origin();
        let s = f64::from(self.pos.voxel_size());
        let f = |i: usize, v: u8| f64::from(o[i]) + f64::from(v) * s;
        (
            [
                f(0, self.aabb_min[0]),
                f(1, self.aabb_min[1]),
                f(2, self.aabb_min[2]),
            ],
            [
                f(0, self.aabb_max[0]),
                f(1, self.aabb_max[1]),
                f(2, self.aabb_max[2]),
            ],
        )
    }
}

#[inline]
fn slice_voxel(face: crate::octree::Face, s: usize, a: usize, b: usize) -> [usize; 3] {
    match face.axis() {
        0 => [a, s, b],
        1 => [a, b, s],
        _ => [s, a, b],
    }
}

#[inline]
fn tangent_extent(face: crate::octree::Face, w: usize, h: usize) -> [usize; 3] {
    match face.axis() {
        0 => [w, 0, h],
        1 => [w, h, 0],
        _ => [0, w, h],
    }
}

/// Greedy-mesh one 32³ octree section into packed quads (`RenderDataFactory`): for each of the six
/// faces and each of the 32 slices, a 32×32 mask of visible faces is merged into rectangles of
/// identical (model, biome, light, layer), at most 16×16 (4-bit size fields).
///
/// A face is hidden when the voxel across it is in the same section (or in a loaded neighbour
/// slice of `borders`) and either its model occludes the opposite face
/// (`ModelQueries.faceOccludes`) or both are the same block and the model culls itself
/// (`cullsSame`: water, glass). A border that is not loaded reads as air, so faces on it are
/// emitted. The quad's light is the light of the voxel in front of it (the voxel's own light when
/// the neighbour is not loaded).
pub fn mesh_octree_section(
    section: &crate::octree::OctreeSection,
    borders: &crate::octree::NeighborBorders,
    models: &dyn crate::bakery::ModelLookup,
) -> SectionQuads {
    use crate::bakery::ModelMeta;
    use crate::octree::{Face, SECTION_EDGE, Voxel, voxel_index};
    use std::collections::HashMap;

    const N: usize = SECTION_EDGE;
    let mut out = SectionQuads {
        pos: section.pos,
        revision: section.revision,
        ..Default::default()
    };
    // Each palette entry's model properties are looked up once; voxels index the palette.
    let (palette, indices) = section.palette_indices();
    let pmeta: Vec<ModelMeta> = palette
        .iter()
        .map(|&v| {
            if v.is_air() {
                ModelMeta::EMPTY
            } else {
                models.meta(v.block_id())
            }
        })
        .collect();
    // A voxel whose model is empty never emits a face: nothing to mesh.
    if pmeta.iter().all(|m| m.is_empty()) {
        return out;
    }
    let pidx = |i: usize| indices.as_ref().map_or(0, |ix| usize::from(ix[i]));
    // Per world axis (0 = X, 1 = Y, 2 = Z) and layer: whether any voxel has a model, and whether
    // every voxel is non-air and occludes all six faces. A slice of a layer without models emits
    // nothing; a face whose neighbouring layer inside the section is all full occluders is hidden
    // for every voxel (each emission path rejects a non-air neighbour that occludes it).
    let mut has_model = [[false; N]; 3];
    let mut occluders = [[0u16; N]; 3];
    if indices.is_none() {
        // Uniform section: every layer of every axis is the one palette entry.
        let m = pmeta[0];
        let full = !palette[0].is_air() && m.face_occludes & 0x3F == 0x3F;
        has_model = [[!m.is_empty(); N]; 3];
        occluders = [[if full { (N * N) as u16 } else { 0 }; N]; 3];
    } else {
        for y in 0..N {
            for z in 0..N {
                for x in 0..N {
                    let pi = pidx(voxel_index(x, y, z));
                    let m = pmeta[pi];
                    if !m.is_empty() {
                        has_model[0][x] = true;
                        has_model[1][y] = true;
                        has_model[2][z] = true;
                    }
                    if !palette[pi].is_air() && m.face_occludes & 0x3F == 0x3F {
                        occluders[0][x] += 1;
                        occluders[1][y] += 1;
                        occluders[2][z] += 1;
                    }
                }
            }
        }
    }
    let full_occluder = |axis: usize, layer: i32| {
        (0..N as i32).contains(&layer) && usize::from(occluders[axis][layer as usize]) == N * N
    };
    let mut metas: HashMap<u32, ModelMeta> = HashMap::new();
    let mut meta_of = |v: Voxel| -> ModelMeta {
        if v.is_air() {
            return ModelMeta::EMPTY;
        }
        *metas
            .entry(v.block_id())
            .or_insert_with(|| models.meta(v.block_id()))
    };

    let water_model_id = models.water_model_id();
    let mut bmin = [N as u8; 3];
    let mut bmax = [0u8; 3];
    // Per slice: `mask` holds each visible face's merge key, `rows[b]` has bit `a` set while the
    // face at (a, b) is visible and not yet merged into a quad. Only cells whose bit is set are
    // read, so `mask` is never cleared.
    let mut mask = vec![0u64; N * N];
    let mut rows = [0u32; N];
    const { assert!(N == 32) };

    for face in Face::ALL {
        let (dx, dy, dz) = face.offset();
        let axis = face.world_axis();
        let step = if face.is_positive() { 1 } else { -1 };
        for s in 0..N {
            if !has_model[axis][s] || full_occluder(axis, s as i32 + step) {
                continue;
            }
            rows = [0u32; N];
            let mut any = false;
            for b in 0..N {
                for a in 0..N {
                    let [x, y, z] = slice_voxel(face, s, a, b);
                    let pi = pidx(voxel_index(x, y, z));
                    let v = palette[pi];
                    let meta = pmeta[pi];
                    if meta.is_empty() {
                        continue;
                    }
                    let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                    let inside = (0..N as i32).contains(&nx)
                        && (0..N as i32).contains(&ny)
                        && (0..N as i32).contains(&nz);
                    let (neighbor, nmeta) = if inside {
                        let ni = pidx(voxel_index(nx as usize, ny as usize, nz as usize));
                        (Some(palette[ni]), pmeta[ni])
                    } else {
                        let nv = borders.get(face, x, y, z);
                        (nv, nv.map_or(ModelMeta::EMPTY, &mut meta_of))
                    };
                    // Waterlogged plants (`kelp`, `seagrass`) carry `MODEL_CONTAINS_FLUID`: emit
                    // the enclosing water face in the translucent bucket (culled against adjacent
                    // water or waterlogged blocks) so kelp reaching the sea surface never leaves a
                    // hole in `dh_water` or in the no-pack water surface, even when the plant's own
                    // cross-model has no `PosY` face.
                    if meta.contains_fluid()
                        && let Some(water_id) = water_model_id
                    {
                        let unwritten_air = neighbor.is_some_and(|n| n.is_air() && n.light() == 0);
                        let skip_fluid_border = ((neighbor.is_none() || unwritten_air)
                            && face != Face::PosY)
                            || (section.pos.detail >= 1 && face != Face::PosY);
                        let occluded_by_neighbor = neighbor.is_some_and(|nv| {
                            !nv.is_air()
                                && (nmeta.face_occludes(face.opposite())
                                    || nmeta.fluid()
                                    || nmeta.contains_fluid())
                        });
                        if !skip_fluid_border && !occluded_by_neighbor {
                            let light = match neighbor {
                                Some(n) if n.light() != 0 => n.light(),
                                _ if v.light() != 0 => v.light(),
                                _ => 0x0F,
                            };
                            out.translucent.push(PackedQuad::new(
                                x as u8,
                                y as u8,
                                z as u8,
                                face.id(),
                                1,
                                1,
                                water_id,
                                v.biome_id(),
                                light & 0xF,
                                (light >> 4) & 0xF,
                            ));
                            let ext = tangent_extent(face, 1, 1);
                            let lo = [x, y, z];
                            for i in 0..3 {
                                let hi = lo[i] + ext[i].max(usize::from(i == face.world_axis()));
                                bmin[i] = bmin[i].min(lo[i] as u8);
                                bmax[i] = bmax[i].max(hi as u8);
                            }
                        }
                    }
                    if !meta.has_face(face) {
                        continue;
                    }
                    if meta.fluid() {
                        // Never emit vertical water walls or undersides into an unloaded border
                        // or unwritten air (e.g. the unpopulated half of a 32³ section beside a
                        // 16×16 loaded chunk), and at coarse LODs (detail >= 1) emit only `+Y`
                        // water surfaces so detail-0/detail-1 steps and coarse springs do not
                        // produce vertical blue ribbons or floating blobs.
                        let unwritten_air = neighbor.is_some_and(|n| n.is_air() && n.light() == 0);
                        if ((neighbor.is_none() || unwritten_air) && face != Face::PosY)
                            || (section.pos.detail >= 1 && face != Face::PosY)
                        {
                            continue;
                        }
                    } else if neighbor.is_none()
                        && ((face == Face::NegY && section.pos.y == 0)
                            || (section.pos.detail >= 1 && face != Face::PosY))
                    {
                        // Never emit underside faces into unloaded void below the solid floor
                        // (`y = 0`), and at coarse LODs (`detail >= 1`) never emit giant vertical
                        // side walls along the unloaded edge of the generated world.
                        continue;
                    }
                    if let Some(nv) = neighbor
                        && !nv.is_air()
                    {
                        let nm = nmeta;
                        if nm.face_occludes(face.opposite())
                            || (meta.culls_same() && nv.block_id() == v.block_id())
                            || (meta.fluid() && nm.contains_fluid())
                        {
                            continue;
                        }
                    }
                    // No neighbour loaded beyond a section border, or an unlit/unwritten
                    // non-occluding neighbour (unwritten air, unlit seagrass/leaves/water in a
                    // chunk whose light was not ready): fall back to the voxel's own light if
                    // non-zero, otherwise open sky 15, so visible surfaces never turn pitch black.
                    let light = match neighbor {
                        Some(n) if n.light() != 0 => n.light(),
                        _ if v.light() != 0 => v.light(),
                        _ => 0x0F,
                    };
                    let biome = if meta.biome_coloured() {
                        v.biome_id()
                    } else {
                        0
                    };
                    mask[b * N + a] = u64::from(meta.model_id)
                        | (u64::from(biome) << 20)
                        | (u64::from(light) << 29)
                        | (u64::from(meta.translucent()) << 37);
                    rows[b] |= 1 << a;
                    any = true;
                }
            }
            if !any {
                continue;
            }
            // Bitmask greedy merge, in the same order as the per-cell scan it replaced: the
            // lowest unmerged face of each row starts a quad, grown right then down.
            for b in 0..N {
                while rows[b] != 0 {
                    let a = rows[b].trailing_zeros() as usize;
                    let key = mask[b * N + a];
                    let mut w = 1;
                    while a + w < N
                        && w < 16
                        && rows[b] & (1 << (a + w)) != 0
                        && mask[b * N + a + w] == key
                    {
                        w += 1;
                    }
                    let run = (((1u64 << w) - 1) << a) as u32;
                    let mut h = 1;
                    while b + h < N
                        && h < 16
                        && rows[b + h] & run == run
                        && mask[(b + h) * N + a..(b + h) * N + a + w]
                            .iter()
                            .all(|&k| k == key)
                    {
                        h += 1;
                    }
                    for row in &mut rows[b..b + h] {
                        *row &= !run;
                    }
                    let [x, y, z] = slice_voxel(face, s, a, b);
                    let q = PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        face.id(),
                        w as u8,
                        h as u8,
                        (key & 0xF_FFFF) as u32,
                        ((key >> 20) & 0x1FF) as u16,
                        ((key >> 29) & 0xF) as u8,
                        ((key >> 33) & 0xF) as u8,
                    );
                    if (key >> 37) & 1 == 1 {
                        out.translucent.push(q);
                    } else {
                        out.opaque.push(q);
                    }
                    let ext = tangent_extent(face, w, h);
                    let lo = [x, y, z];
                    for i in 0..3 {
                        let hi = lo[i] + ext[i].max(usize::from(i == face.world_axis()));
                        bmin[i] = bmin[i].min(lo[i] as u8);
                        bmax[i] = bmax[i].max(hi as u8);
                    }
                }
            }
        }
    }
    if !out.is_empty() {
        out.aabb_min = bmin;
        out.aabb_max = bmax;
    }
    out
}

/// The mesher as it was before the palette table and slice skips: the oracle
/// `mesh_octree_section` must match quad for quad.
/// The previous per-voxel mesher, kept as the oracle for [`mesh_octree_section`] (tests, and
/// `DS_MESH_ORACLE=1` in a running game, which compares both on every section and logs mismatches).
pub(crate) fn mesh_octree_section_reference(
    section: &crate::octree::OctreeSection,
    borders: &crate::octree::NeighborBorders,
    models: &dyn crate::bakery::ModelLookup,
) -> SectionQuads {
    use crate::bakery::ModelMeta;
    use crate::octree::{Face, SECTION_EDGE, Voxel, voxel_index};
    use std::collections::HashMap;

    const N: usize = SECTION_EDGE;
    let mut out = SectionQuads {
        pos: section.pos,
        revision: section.revision,
        ..Default::default()
    };
    let dense = section.to_dense();
    let mut metas: HashMap<u32, ModelMeta> = HashMap::new();
    let mut meta_of = |v: Voxel| -> ModelMeta {
        if v.is_air() {
            return ModelMeta::EMPTY;
        }
        *metas
            .entry(v.block_id())
            .or_insert_with(|| models.meta(v.block_id()))
    };

    let water_model_id = models.water_model_id();
    let mut bmin = [N as u8; 3];
    let mut bmax = [0u8; 3];
    let mut mask = vec![0u64; N * N];
    let mut used = vec![false; N * N];

    for face in Face::ALL {
        let (dx, dy, dz) = face.offset();
        for s in 0..N {
            mask.iter_mut().for_each(|m| *m = 0);
            used.iter_mut().for_each(|u| *u = false);
            let mut any = false;
            for b in 0..N {
                for a in 0..N {
                    let [x, y, z] = slice_voxel(face, s, a, b);
                    let v = dense[voxel_index(x, y, z)];
                    let meta = meta_of(v);
                    if meta.is_empty() {
                        continue;
                    }
                    let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                    let inside = (0..N as i32).contains(&nx)
                        && (0..N as i32).contains(&ny)
                        && (0..N as i32).contains(&nz);
                    let neighbor = if inside {
                        Some(dense[voxel_index(nx as usize, ny as usize, nz as usize)])
                    } else {
                        borders.get(face, x, y, z)
                    };
                    // Waterlogged plants (`kelp`, `seagrass`) carry `MODEL_CONTAINS_FLUID`: emit
                    // the enclosing water face in the translucent bucket (culled against adjacent
                    // water or waterlogged blocks) so kelp reaching the sea surface never leaves a
                    // hole in `dh_water` or in the no-pack water surface, even when the plant's own
                    // cross-model has no `PosY` face.
                    if meta.contains_fluid()
                        && let Some(water_id) = water_model_id
                    {
                        let unwritten_air = neighbor.is_some_and(|n| n.is_air() && n.light() == 0);
                        let skip_fluid_border = ((neighbor.is_none() || unwritten_air)
                            && face != Face::PosY)
                            || (section.pos.detail >= 1 && face != Face::PosY);
                        let occluded_by_neighbor = neighbor.is_some_and(|nv| {
                            !nv.is_air() && {
                                let nm = meta_of(nv);
                                nm.face_occludes(face.opposite())
                                    || nm.fluid()
                                    || nm.contains_fluid()
                            }
                        });
                        if !skip_fluid_border && !occluded_by_neighbor {
                            let light = match neighbor {
                                Some(n) if n.light() != 0 => n.light(),
                                _ if v.light() != 0 => v.light(),
                                _ => 0x0F,
                            };
                            out.translucent.push(PackedQuad::new(
                                x as u8,
                                y as u8,
                                z as u8,
                                face.id(),
                                1,
                                1,
                                water_id,
                                v.biome_id(),
                                light & 0xF,
                                (light >> 4) & 0xF,
                            ));
                            let ext = tangent_extent(face, 1, 1);
                            let lo = [x, y, z];
                            for i in 0..3 {
                                let hi = lo[i] + ext[i].max(usize::from(i == face.world_axis()));
                                bmin[i] = bmin[i].min(lo[i] as u8);
                                bmax[i] = bmax[i].max(hi as u8);
                            }
                        }
                    }
                    if !meta.has_face(face) {
                        continue;
                    }
                    if meta.fluid() {
                        // Never emit vertical water walls or undersides into an unloaded border
                        // or unwritten air (e.g. the unpopulated half of a 32³ section beside a
                        // 16×16 loaded chunk), and at coarse LODs (detail >= 1) emit only `+Y`
                        // water surfaces so detail-0/detail-1 steps and coarse springs do not
                        // produce vertical blue ribbons or floating blobs.
                        let unwritten_air = neighbor.is_some_and(|n| n.is_air() && n.light() == 0);
                        if ((neighbor.is_none() || unwritten_air) && face != Face::PosY)
                            || (section.pos.detail >= 1 && face != Face::PosY)
                        {
                            continue;
                        }
                    } else if neighbor.is_none()
                        && ((face == Face::NegY && section.pos.y == 0)
                            || (section.pos.detail >= 1 && face != Face::PosY))
                    {
                        // Never emit underside faces into unloaded void below the solid floor
                        // (`y = 0`), and at coarse LODs (`detail >= 1`) never emit giant vertical
                        // side walls along the unloaded edge of the generated world.
                        continue;
                    }
                    if let Some(nv) = neighbor
                        && !nv.is_air()
                    {
                        let nm = meta_of(nv);
                        if nm.face_occludes(face.opposite())
                            || (meta.culls_same() && nv.block_id() == v.block_id())
                            || (meta.fluid() && nm.contains_fluid())
                        {
                            continue;
                        }
                    }
                    // No neighbour loaded beyond a section border, or an unlit/unwritten
                    // non-occluding neighbour (unwritten air, unlit seagrass/leaves/water in a
                    // chunk whose light was not ready): fall back to the voxel's own light if
                    // non-zero, otherwise open sky 15, so visible surfaces never turn pitch black.
                    let light = match neighbor {
                        Some(n) if n.light() != 0 => n.light(),
                        _ if v.light() != 0 => v.light(),
                        _ => 0x0F,
                    };
                    let biome = if meta.biome_coloured() {
                        v.biome_id()
                    } else {
                        0
                    };
                    mask[b * N + a] = u64::from(meta.model_id)
                        | (u64::from(biome) << 20)
                        | (u64::from(light) << 29)
                        | (u64::from(meta.translucent()) << 37);
                    any = true;
                }
            }
            if !any {
                continue;
            }
            for b in 0..N {
                for a in 0..N {
                    let key = mask[b * N + a];
                    if key == 0 || used[b * N + a] {
                        continue;
                    }
                    let mut w = 1;
                    while a + w < N && w < 16 && mask[b * N + a + w] == key && !used[b * N + a + w]
                    {
                        w += 1;
                    }
                    let mut h = 1;
                    'grow: while b + h < N && h < 16 {
                        for aa in a..a + w {
                            if mask[(b + h) * N + aa] != key || used[(b + h) * N + aa] {
                                break 'grow;
                            }
                        }
                        h += 1;
                    }
                    for bb in b..b + h {
                        for aa in a..a + w {
                            used[bb * N + aa] = true;
                        }
                    }
                    let [x, y, z] = slice_voxel(face, s, a, b);
                    let q = PackedQuad::new(
                        x as u8,
                        y as u8,
                        z as u8,
                        face.id(),
                        w as u8,
                        h as u8,
                        (key & 0xF_FFFF) as u32,
                        ((key >> 20) & 0x1FF) as u16,
                        ((key >> 29) & 0xF) as u8,
                        ((key >> 33) & 0xF) as u8,
                    );
                    if (key >> 37) & 1 == 1 {
                        out.translucent.push(q);
                    } else {
                        out.opaque.push(q);
                    }
                    let ext = tangent_extent(face, w, h);
                    let lo = [x, y, z];
                    for i in 0..3 {
                        let hi = lo[i] + ext[i].max(usize::from(i == face.world_axis()));
                        bmin[i] = bmin[i].min(lo[i] as u8);
                        bmax[i] = bmax[i].max(hi as u8);
                    }
                }
            }
        }
    }
    if !out.is_empty() {
        out.aabb_min = bmin;
        out.aabb_max = bmax;
    }
    out
}

#[cfg(test)]
mod octree_mesh_tests {
    use super::*;
    use crate::bakery::{
        MODEL_BIOME_COLOURED, MODEL_CULLS_SAME, MODEL_FLUID, MODEL_FULLY_OPAQUE, MODEL_TRANSLUCENT,
        ModelMeta,
    };
    use crate::octree::{Face, NeighborBorders, OctreeSection, OctreeSectionPos, Voxel};

    const STONE: u32 = 1;
    const LOG: u32 = 2;
    const LEAVES: u32 = 3;
    const WATER: u32 = 4;

    fn models(id: u32) -> ModelMeta {
        match id {
            STONE | LOG => ModelMeta {
                model_id: id,
                flags: MODEL_FULLY_OPAQUE,
                face_exists: 0x3F,
                face_occludes: 0x3F,
                light_emission: 0,
            },
            // Leaves: every face exists but none occludes (cut-out texture), biome tinted.
            LEAVES => ModelMeta {
                model_id: 3,
                flags: MODEL_BIOME_COLOURED,
                face_exists: 0x3F,
                face_occludes: 0,
                light_emission: 0,
            },
            WATER => ModelMeta {
                model_id: 4,
                flags: MODEL_TRANSLUCENT | MODEL_FLUID | MODEL_CULLS_SAME | MODEL_BIOME_COLOURED,
                face_exists: 0x3F,
                face_occludes: 0,
                light_emission: 0,
            },
            _ => ModelMeta::EMPTY,
        }
    }

    fn pos() -> OctreeSectionPos {
        OctreeSectionPos::new(0, 0, 2, 0)
    }

    fn area(quads: &[PackedQuad], face: Face, plane: impl Fn(&PackedQuad) -> u8, at: u8) -> u32 {
        quads
            .iter()
            .filter(|q| q.face() == face.id() && plane(q) == at)
            .map(|q| u32::from(q.width()) * u32::from(q.height()))
            .sum()
    }

    #[test]
    fn packed_quad_is_eight_bytes_and_roundtrips_every_field() {
        assert_eq!(std::mem::size_of::<PackedQuad>(), 8);
        let q = PackedQuad::new(31, 17, 5, 5, 16, 3, 0xF_FFFF, 0x1FF, 15, 9);
        assert_eq!(
            (q.x(), q.y(), q.z(), q.face(), q.width(), q.height()),
            (31, 17, 5, 5, 16, 3)
        );
        assert_eq!(
            (q.model_id(), q.biome_id(), q.sky_light(), q.block_light()),
            (0xF_FFFF, 0x1FF, 15, 9)
        );
        assert_eq!(q.light(), 0x9F);
        // Bit positions are quads3.vert's: face 0-2, w 3-6, h 7-10, z 11, y 16, x 21, model 26.
        let q = PackedQuad::new(1, 2, 3, 4, 2, 3, 7, 0, 0, 0);
        assert_eq!(
            q.0,
            4 | (1 << 3) | (2 << 7) | (3 << 11) | (2 << 16) | (1 << 21) | (7 << 26)
        );
        let bytes = bytemuck::bytes_of(&q);
        assert_eq!(u64::from_le_bytes(bytes.try_into().unwrap()), q.0);
        // Out-of-range input is masked and sizes clamp, never panic.
        let q = PackedQuad::new(40, 0, 0, 9, 0, 99, 0, 0, 0, 0);
        assert_eq!((q.x(), q.face(), q.width(), q.height()), (8, 1, 1, 16));
        assert!(PackedQuad::default().is_empty());
    }

    /// Every visible voxel face of a section with canopies, overhangs, caves and water is covered
    /// by exactly one quad: no missing and no overlapping faces.
    #[test]
    fn greedy_quads_cover_each_visible_face_exactly_once() {
        use std::collections::HashMap;
        const N: usize = 32;
        let mut s = OctreeSection::filled(pos(), Voxel::air_with_light(15, 0));
        // Terrain with a cave and an overhang.
        for x in 0..N {
            for z in 0..N {
                let h = 8 + (x / 6 + z / 5) % 4;
                for y in 0..h {
                    let cave =
                        (10..14).contains(&x) && (12..20).contains(&z) && (4..7).contains(&y);
                    if !cave {
                        s.set(x, y, z, Voxel::new(STONE, 0, 0, 0));
                    }
                }
            }
        }
        for x in 20..28 {
            for z in 4..10 {
                s.set(x, 18, z, Voxel::new(STONE, 0, 15, 0)); // floating overhang slab
            }
        }
        // Tree: trunk plus leaf canopy with air gaps.
        for y in 10..16 {
            s.set(16, y, 16, Voxel::new(LOG, 0, 15, 0));
        }
        for x in 13..20usize {
            for z in 13..20usize {
                for y in 15..19usize {
                    if (x + y + z) % 5 != 0 {
                        s.set(x, y, z, Voxel::new(LEAVES, 3, 15, 0));
                    }
                }
            }
        }
        // A water pool.
        for x in 2..9 {
            for z in 22..30 {
                for y in 6..10 {
                    s.set(x, y, z, Voxel::new(WATER, 1, 15, 0));
                }
            }
        }

        let dense = s.to_dense();
        let at = |x: i32, y: i32, z: i32| {
            dense[crate::octree::voxel_index(x as usize, y as usize, z as usize)]
        };
        let mut expected: HashMap<([i32; 3], u8), u32> = HashMap::new();
        for x in 0..N as i32 {
            for y in 0..N as i32 {
                for z in 0..N as i32 {
                    let v = at(x, y, z);
                    let meta = models(v.block_id());
                    if v.is_air() || meta.is_empty() {
                        continue;
                    }
                    for face in Face::ALL {
                        if !meta.has_face(face) {
                            continue;
                        }
                        let (dx, dy, dz) = face.offset();
                        let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                        if (0..N as i32).contains(&nx)
                            && (0..N as i32).contains(&ny)
                            && (0..N as i32).contains(&nz)
                        {
                            let nv = at(nx, ny, nz);
                            if !nv.is_air() {
                                let nm = models(nv.block_id());
                                if nm.face_occludes(face.opposite())
                                    || (meta.culls_same() && nv.block_id() == v.block_id())
                                {
                                    continue;
                                }
                            }
                        }
                        expected.insert(([x, y, z], face.id()), 0);
                    }
                }
            }
        }
        assert!(expected.len() > 500);

        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        for q in m.opaque.iter().chain(&m.translucent) {
            let face = Face::ALL[q.face() as usize];
            let ext = tangent_extent(face, usize::from(q.width()), usize::from(q.height()));
            let lo = [q.x() as usize, q.y() as usize, q.z() as usize];
            for dx in 0..ext[0].max(usize::from(face.world_axis() == 0)) {
                for dy in 0..ext[1].max(usize::from(face.world_axis() == 1)) {
                    for dz in 0..ext[2].max(usize::from(face.world_axis() == 2)) {
                        let v = [
                            (lo[0] + dx) as i32,
                            (lo[1] + dy) as i32,
                            (lo[2] + dz) as i32,
                        ];
                        match expected.get_mut(&(v, q.face())) {
                            Some(n) => *n += 1,
                            None => panic!("quad covers a hidden face at {v:?} face {}", q.face()),
                        }
                    }
                }
            }
        }
        for (key, n) in &expected {
            assert_eq!(*n, 1, "face {key:?} covered {n} times");
        }
    }

    #[test]
    fn full_stone_section_is_24_greedy_quads_with_aabb() {
        let s = OctreeSection::filled(pos(), Voxel::new(STONE, 0, 15, 0));
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        // 6 faces x (32/16)^2 quads of 16x16.
        assert_eq!(m.opaque_count(), 24);
        assert!(m.translucent.is_empty());
        assert_eq!(m.aabb_min, [0, 0, 0]);
        assert_eq!(m.aabb_max, [32, 32, 32]);
        assert!(m.opaque.iter().all(|q| q.width() == 16 && q.height() == 16));
        assert_eq!(m.index_counts(), (144, 0));
    }

    #[test]
    fn tree_canopy_air_gap_trunk_and_ground() {
        let mut s = OctreeSection::new(pos());
        for z in 0..32 {
            for x in 0..32 {
                s.fill_column(x, z, 0, 4, Voxel::new(STONE, 1, 15, 0));
            }
        }
        s.fill_column(16, 16, 4, 10, Voxel::new(LOG, 1, 15, 0));
        for z in 14..19 {
            for x in 14..19 {
                s.fill_column(x, z, 10, 12, Voxel::new(LEAVES, 1, 15, 0));
            }
        }
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        // Ground top face at y = 3 covers everything except the trunk's footprint.
        assert_eq!(area(&m.opaque, Face::PosY, |q| q.y(), 3), 1023);
        // Trunk sides stand in the air gap: one 1x6 quad per side face.
        for face in [Face::PosX, Face::NegX, Face::PosZ, Face::NegZ] {
            let quads: Vec<_> = m
                .opaque
                .iter()
                .filter(|q| q.face() == face.id() && (q.x(), q.z()) == (16, 16) && q.y() == 4)
                .collect();
            assert_eq!(quads.len(), 1, "{face:?}");
            let q = quads[0];
            let vertical = if face.axis() == 2 {
                q.width()
            } else {
                q.height()
            };
            assert_eq!(vertical, 6, "{face:?}");
        }
        // Canopy underside: 25 leaves minus the one resting on the trunk (log occludes it).
        assert_eq!(area(&m.opaque, Face::NegY, |q| q.y(), 10), 24);
        // Leaves keep their own tint row; trunk top still shows under the non-occluding leaf? No:
        // the leaf above is non-occluding, so the trunk's top face is emitted.
        assert_eq!(area(&m.opaque, Face::PosY, |q| q.y(), 9), 1);
        assert!(
            m.opaque
                .iter()
                .filter(|q| q.model_id() == LEAVES)
                .all(|q| q.biome_id() == 1)
        );
        // No face is emitted in the air gap beside the trunk.
        assert!(
            m.opaque
                .iter()
                .all(|q| !(q.face() == Face::PosY.id() && q.y() > 3 && q.y() < 9))
        );
        assert_eq!((m.aabb_min[1], m.aabb_max[1]), (0, 12));
    }

    #[test]
    fn water_over_terrain_keeps_ground_and_goes_to_translucent_slice() {
        let mut s = OctreeSection::new(pos());
        for z in 0..32 {
            for x in 0..32 {
                s.fill_column(x, z, 0, 4, Voxel::new(STONE, 0, 15, 0));
                s.fill_column(x, z, 4, 6, Voxel::new(WATER, 2, 15, 0));
            }
        }
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        // Underwater terrain top is visible through the (non-occluding) water.
        assert_eq!(area(&m.opaque, Face::PosY, |q| q.y(), 3), 1024);
        // Water top at y = 5; same-block faces inside the volume are culled (cullsSame).
        assert_eq!(area(&m.translucent, Face::PosY, |q| q.y(), 5), 1024);
        assert_eq!(area(&m.translucent, Face::PosY, |q| q.y(), 4), 0);
        assert_eq!(area(&m.translucent, Face::NegY, |q| q.y(), 4), 0);
        assert!(m.translucent.iter().all(|q| q.biome_id() == 2));
    }

    #[test]
    fn cross_section_borders_cull_shared_faces() {
        let mut a = OctreeSection::new(pos());
        for z in 0..32 {
            for y in 0..32 {
                a.fill_column(31, z, y, y + 1, Voxel::new(STONE, 0, 15, 0));
            }
        }
        let east_full = OctreeSection::filled(
            OctreeSectionPos::new(0, 1, 0, 0),
            Voxel::new(STONE, 0, 15, 0),
        );
        let east_air = OctreeSection::filled(
            OctreeSectionPos::new(0, 1, 0, 0),
            Voxel::air_with_light(15, 0),
        );

        let mut n: [Option<&OctreeSection>; 6] = [None; 6];
        let unloaded = mesh_octree_section(&a, &NeighborBorders::from_neighbors(n), &models);
        n[Face::PosX as usize] = Some(&east_full);
        let culled = mesh_octree_section(&a, &NeighborBorders::from_neighbors(n), &models);
        n[Face::PosX as usize] = Some(&east_air);
        let open = mesh_octree_section(&a, &NeighborBorders::from_neighbors(n), &models);

        let px = |m: &SectionQuads| area(&m.opaque, Face::PosX, |q| q.x(), 31);
        assert_eq!(px(&unloaded), 1024, "unloaded border reads as air");
        assert_eq!(px(&culled), 0, "stone neighbour hides the shared wall");
        assert_eq!(px(&open), 1024, "air neighbour keeps it");
        assert_eq!(unloaded.opaque, open.opaque);
        assert!(culled.opaque_count() < open.opaque_count());
        // The wall on the other side of the section is untouched by the east border.
        assert_eq!(area(&culled.opaque, Face::NegX, |q| q.x(), 31), 1024);
    }

    #[test]
    fn quad_light_comes_from_the_voxel_in_front() {
        let mut s = OctreeSection::new(pos());
        s.set(5, 5, 5, Voxel::new(STONE, 0, 0, 0));
        s.set(5, 6, 5, Voxel::air_with_light(12, 3));
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        let top = m
            .opaque
            .iter()
            .find(|q| q.face() == Face::PosY.id())
            .unwrap();
        assert_eq!((top.sky_light(), top.block_light()), (12, 3));
    }

    #[test]
    fn unwritten_air_beside_and_under_an_overhang_is_open_sky() {
        let mut s = OctreeSection::new(pos());
        s.set(5, 5, 5, Voxel::new(STONE, 0, 15, 0));
        // Solid above the unwritten air west of the stone: still lit, as distant columns hold no caves.
        // Written air keeps its own light.
        s.set(4, 9, 5, Voxel::new(STONE, 0, 15, 0));
        s.set(5, 5, 6, Voxel::air_with_light(3, 0));
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        let sky = |face: Face| {
            m.opaque
                .iter()
                .find(|q| q.face() == face.id() && q.x() == 5 && q.y() == 5 && q.z() == 5)
                .unwrap()
                .sky_light()
        };
        assert_eq!(sky(Face::NegX), 15);
        assert_eq!(sky(Face::PosZ), 3);
    }

    #[test]
    fn fluid_skips_unloaded_border_side_walls_and_coarse_undersides() {
        let mut s = OctreeSection::new(OctreeSectionPos::new(1, 0, 2, 0));
        // Water touching the +X border (x = 31) with no neighbour loaded.
        s.set(31, 4, 4, Voxel::new(WATER, 1, 15, 0));
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        assert!(
            m.translucent.iter().any(|q| q.face() == Face::PosY.id()),
            "top water face is still emitted"
        );
        assert!(
            !m.translucent.iter().any(|q| q.face() == Face::PosX.id()),
            "unloaded border side wall is not emitted for fluids"
        );
        assert!(
            !m.translucent.iter().any(|q| q.face() == Face::NegY.id()),
            "coarse-LOD fluid underside is skipped"
        );
    }

    #[test]
    fn coarse_mesh_covers_both_octants_without_emitting_seam_walls() {
        let mut s = OctreeSection::new(OctreeSectionPos::new(1, 0, 0, 0));
        // Solid bridge across the x=15 | x=16 octant boundary.
        s.set(15, 2, 2, Voxel::new(STONE, 0, 15, 0));
        s.set(16, 2, 2, Voxel::new(STONE, 0, 15, 0));
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        assert_eq!(area(&m.opaque, Face::PosY, |q| q.y(), 2), 2);
        assert_eq!(area(&m.opaque, Face::PosX, |q| q.x(), 15), 0);
        assert_eq!(area(&m.opaque, Face::NegX, |q| q.x(), 16), 0);
    }

    #[test]
    fn y0_section_skips_unloaded_bottom_face() {
        let s = OctreeSection::filled(
            OctreeSectionPos::new(0, 0, 0, 0),
            Voxel::new(STONE, 0, 15, 0),
        );
        let m = mesh_octree_section(&s, &NeighborBorders::none(), &models);
        assert!(
            !m.opaque.iter().any(|q| q.face() == Face::NegY.id()),
            "unloaded y=0 bottom face is not emitted"
        );
        assert_eq!(m.opaque_count(), 20);
    }

    #[test]
    fn kelp_at_surface_emits_water_top_face_and_culls_internal_water_walls() {
        use crate::bakery::{MODEL_CONTAINS_FLUID, MODEL_PACK_SKIP_PLANT, ModelLookup, ModelMeta};
        const KELP: u32 = 9;
        struct WaterKelpModels;
        impl ModelLookup for WaterKelpModels {
            fn meta(&self, block_id: u32) -> ModelMeta {
                if block_id == KELP {
                    // Cross-model kelp: only side faces exist, no +Y face, waterlogged.
                    ModelMeta {
                        model_id: KELP,
                        flags: MODEL_CONTAINS_FLUID | MODEL_PACK_SKIP_PLANT,
                        face_exists: 0b111100,
                        face_occludes: 0,
                        light_emission: 0,
                    }
                } else {
                    models(block_id)
                }
            }
            fn water_model_id(&self) -> Option<u32> {
                Some(WATER)
            }
        }

        let mut s = OctreeSection::new(OctreeSectionPos::new(0, 0, 2, 0));
        // Sea surface at y=10: water at (4,10,5) and (6,10,5), kelp reaching surface at (5,10,5),
        // submerged kelp at (5,9,5) directly under the surface kelp.
        s.set(4, 10, 5, Voxel::new(WATER, 2, 15, 0));
        s.set(5, 10, 5, Voxel::new(KELP, 2, 15, 0));
        s.set(6, 10, 5, Voxel::new(WATER, 2, 15, 0));
        s.set(5, 9, 5, Voxel::new(KELP, 2, 15, 0));
        s.set(5, 11, 5, Voxel::air_with_light(15, 0));

        let m = mesh_octree_section(&s, &NeighborBorders::none(), &WaterKelpModels);
        // Surface kelp emits a translucent water +Y face at (5,10,5) so there is no sea hole.
        assert!(
            m.translucent.iter().any(|q| {
                q.model_id() == WATER
                    && q.face() == Face::PosY.id()
                    && q.x() == 5
                    && q.y() == 10
                    && q.z() == 5
            }),
            "kelp reaching sea surface must emit a translucent water top face"
        );
        // Submerged kelp at (5,9,5) has kelp above it -> no internal water +Y face at y=9.
        assert!(
            !m.translucent.iter().any(|q| {
                q.model_id() == WATER
                    && q.face() == Face::PosY.id()
                    && q.x() == 5
                    && q.y() == 9
                    && q.z() == 5
            }),
            "submerged kelp must not emit an internal water top face"
        );
        // Adjacent water at (4,10,5) must not emit an internal +X wall against kelp at (5,10,5).
        assert!(
            !m.translucent.iter().any(|q| {
                q.model_id() == WATER
                    && q.face() == Face::PosX.id()
                    && q.x() == 4
                    && q.y() == 10
                    && q.z() == 5
            }),
            "water beside kelp must cull its internal side wall"
        );
    }

    /// Synthetic terrain for the mesher comparison: a hash-noise height field with a sea, kelp,
    /// leaf blobs and an all-stone floor, cut into sections below, at and above the surface.
    fn terrain_section(seed: u32, base_y: i32, detail: u8) -> OctreeSection {
        const KELP: u32 = 5;
        let hash = |x: i32, z: i32| -> u32 {
            let mut h =
                (x as u32).wrapping_mul(0x9E37_79B9) ^ (z as u32).wrapping_mul(0x85EB_CA6B) ^ seed;
            h ^= h >> 15;
            h = h.wrapping_mul(0x2C1B_3C6D);
            h ^ (h >> 12)
        };
        let mut s = OctreeSection::new(OctreeSectionPos::new(detail, 0, base_y.div_euclid(32), 0));
        for z in 0..32 {
            for x in 0..32 {
                let h = 30 + (hash(x as i32 / 4, z as i32 / 4) % 24) as i32 - 12;
                for y in 0..32 {
                    let wy = base_y + y as i32;
                    let id = if wy < h {
                        STONE
                    } else if wy < 24 {
                        if hash(x as i32, z as i32) % 7 == 0 && wy == h {
                            KELP
                        } else {
                            WATER
                        }
                    } else if wy < h + 4 && hash(x as i32 + 99, z as i32) % 13 == 0 {
                        LEAVES
                    } else {
                        continue;
                    };
                    let sky = if wy >= h { 15 } else { 0 };
                    s.set(
                        x,
                        y,
                        z,
                        Voxel::new(id, (hash(x as i32, 7) % 3) as u16, sky, 0),
                    );
                }
            }
        }
        s
    }

    struct BenchModels;
    impl crate::bakery::ModelLookup for BenchModels {
        fn meta(&self, id: u32) -> ModelMeta {
            if id == 5 {
                return ModelMeta {
                    model_id: 5,
                    flags: crate::bakery::MODEL_CONTAINS_FLUID,
                    face_exists: 0x0F,
                    face_occludes: 0,
                    light_emission: 0,
                };
            }
            models(id)
        }
        fn water_model_id(&self) -> Option<u32> {
            Some(WATER)
        }
    }

    /// The palette-table mesher emits exactly the reference mesher's quads (same order) across
    /// buried, surface, sea and sky sections, with and without loaded neighbours, at detail 0 and 1;
    /// `--ignored --nocapture` also prints the time per section of each.
    #[test]
    fn palette_mesher_matches_the_reference_quad_for_quad() {
        let mut cases = Vec::new();
        for seed in 0..6u32 {
            for base_y in [-32, 0, 32, 64] {
                for detail in [0u8, 1] {
                    let s = terrain_section(seed, base_y, detail);
                    let above = terrain_section(seed, base_y + 32, detail);
                    let below = terrain_section(seed, base_y - 32, detail);
                    let east = terrain_section(seed + 1, base_y, detail);
                    let mut n: [Option<&OctreeSection>; 6] = [None; 6];
                    n[Face::PosY as usize] = Some(&above);
                    n[Face::NegY as usize] = Some(&below);
                    n[Face::PosX as usize] = Some(&east);
                    let loaded = NeighborBorders::from_neighbors(n);
                    cases.push((s.clone(), NeighborBorders::none()));
                    cases.push((s, loaded));
                }
            }
        }
        // Uniform sections (no index array): solid, water and leaves, alone and beside terrain.
        for (i, v) in [STONE, WATER, LEAVES].into_iter().enumerate() {
            let pos = OctreeSectionPos::new(0, i as i32, 1, 0);
            let s = OctreeSection::filled(pos, Voxel::new(v, 1, 15, 0));
            let side = terrain_section(i as u32, 32, 0);
            let mut n: [Option<&OctreeSection>; 6] = [None; 6];
            n[Face::PosX as usize] = Some(&side);
            n[Face::NegY as usize] = Some(&side);
            cases.push((s.clone(), NeighborBorders::none()));
            cases.push((s, NeighborBorders::from_neighbors(n)));
        }
        let models = BenchModels;
        for (s, b) in &cases {
            let new = mesh_octree_section(s, b, &models);
            let old = mesh_octree_section_reference(s, b, &models);
            assert_eq!(new.opaque, old.opaque, "opaque quads at {:?}", s.pos);
            assert_eq!(
                new.translucent, old.translucent,
                "translucent quads at {:?}",
                s.pos
            );
            assert_eq!((new.aabb_min, new.aabb_max), (old.aabb_min, old.aabb_max));
        }
    }

    /// Time per section of the current and the reference mesher on the same synthetic terrain.
    /// `cargo test -p distantsunrises --release --lib mesh::tests::mesher_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing, run by hand"]
    fn mesher_timing() {
        let cases: Vec<_> = (0..16u32)
            .flat_map(|seed| [-32, 0, 32, 64].map(move |y| (seed, y)))
            .map(|(seed, y)| terrain_section(seed, y, 0))
            .collect();
        let borders = NeighborBorders::none();
        let models = BenchModels;
        let time = |f: &dyn Fn(&OctreeSection) -> SectionQuads| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for s in &cases {
                    std::hint::black_box(f(s));
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / cases.len() as f64);
            }
            best
        };
        let new = time(&|s| mesh_octree_section(s, &borders, &models));
        let old = time(&|s| mesh_octree_section_reference(s, &borders, &models));
        println!(
            "mesher_timing: reference {old:.1} us/section, current {new:.1} us/section ({} sections)",
            cases.len()
        );
    }
}
