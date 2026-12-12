"""Fix 2 of docs/ds-fill-recon.md: re-mesh a neighbour only when the shared border changed.

Run from extras/mods/distant-sunrises. Keeps a 64-bit hash per (section, face) of the exact border
layer a neighbour's mesh reads (`NeighborBorders::extract_slab`), O(N^2) per face. In
`Pipeline::queue` a neighbour is re-queued only for faces whose hash changed since the section was
last queued (absent section = its own sentinel, so a section appearing or vanishing still counts).
"""

from pathlib import Path


def sub(path, old, new, cnt=1):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert s.count(old) == cnt, (path, old[:70], s.count(old))
    p.write_text(s.replace(old, new), encoding="utf-8")


P = "src/pipeline.rs"
sub(P, """    /// Sections waiting to mesh, per dimension (bucket queue, deduplicated).
    dirty: HashMap<String, crate::mesh_queue::MeshQueue>,
""", """    /// Sections waiting to mesh, per dimension (bucket queue, deduplicated).
    dirty: HashMap<String, crate::mesh_queue::MeshQueue>,
    /// Per section, a hash of each face's border layer as of its last `queue` (fix 2): a
    /// neighbour is re-meshed only when the face it touches changed.
    face_sigs: HashMap<String, HashMap<OctreeSectionPos, [u64; 6]>>,
""")
sub(P, """        let meshed = self.meshed.get(dim);
        let queue = self.dirty.entry(dim.to_owned()).or_default();
        let mut push = |pos: OctreeSectionPos| {
            queue.push(pos);
        };
        for pos in positions {
            push(pos);
            // Re-mesh same-detail neighbours so touching border walls are culled or exposed.
            if let Some(live) = meshed {
                for face in Face::ALL {
                    let nb = pos.neighbor(face);
                    if live.contains(&nb) {
                        push(nb);
                    }
                }
            }
        }""", """        let meshed = self.meshed.get(dim);
        let store = self.stores.get(dim);
        let sigs = self.face_sigs.entry(dim.to_owned()).or_default();
        let queue = self.dirty.entry(dim.to_owned()).or_default();
        for pos in positions {
            queue.push(pos);
            // Re-mesh a same-detail neighbour only when the border layer it reads changed, so
            // touching walls are culled or exposed without re-meshing unchanged neighbours.
            let new = store
                .and_then(|s| s.section(pos))
                .map_or([ABSENT_FACE; 6], face_signatures);
            let old = if new == [ABSENT_FACE; 6] {
                sigs.remove(&pos)
            } else {
                sigs.insert(pos, new)
            }
            .unwrap_or([ABSENT_FACE; 6]);
            if let Some(live) = meshed {
                for face in Face::ALL {
                    let nb = pos.neighbor(face);
                    if !live.contains(&nb) {
                        continue;
                    }
                    if new[face as usize] == old[face as usize] {
                        crate::frame_log::count(crate::frame_log::Ctr::NeighbourSkipped, 1);
                        continue;
                    }
                    queue.push(nb);
                }
            }
        }""")
sub(P, """fn propagate_with_opacities(""", """/// Face signature of a section that isn't stored.
const ABSENT_FACE: u64 = u64::MAX;

/// Hash of each face's border layer: for `face`, the layer the neighbour across `face` reads
/// (`NeighborBorders::extract_slab(section, face.opposite())`). O(6 N^2).
fn face_signatures(section: &crate::octree::OctreeSection) -> [u64; 6] {
    let mut out = [0u64; 6];
    for face in Face::ALL {
        let slab = crate::octree::NeighborBorders::extract_slab(section, face.opposite());
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in slab.iter() {
            h = (h.rotate_left(5) ^ v.0).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        out[face as usize] = if h == ABSENT_FACE { h - 1 } else { h };
    }
    out
}

fn propagate_with_opacities(""")
# Forget signatures with the section: eviction, dimension forget, clear.
sub(P, """                    kept.keep(&section, complete);
                    if let Some(m) = p.meshed.get_mut(&dim) {
                        m.remove(&pos);
                    }""", """                    kept.keep(&section, complete);
                    if let Some(m) = p.meshed.get_mut(&dim) {
                        m.remove(&pos);
                    }
                    if let Some(s) = p.face_sigs.get_mut(&dim) {
                        s.remove(&pos);
                    }""")
sub(P, """        self.dirty.remove(dim);
        self.evict_limit.remove(dim);""", """        self.dirty.remove(dim);
        self.face_sigs.remove(dim);
        self.evict_limit.remove(dim);""")
sub(P, """        self.stores.clear();
        self.dirty.clear();""", """        self.stores.clear();
        self.dirty.clear();
        self.face_sigs.clear();""")
F = "src/frame_log.rs"
sub(F, """    /// Queued mesh entries dropped at pop because their section left the desired set.
    MeshCancelled,
}""", """    /// Queued mesh entries dropped at pop because their section left the desired set.
    MeshCancelled,
    /// Neighbour re-meshes skipped because the shared border didn't change.
    NeighbourSkipped,
}""")
sub(F, """    "mesh_cancelled",
];
static CTRS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];""", """    "mesh_cancelled",
    "neighbour_skipped",
];
static CTRS: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];""")
sub(F, "const CTR_NAMES: [&str; 23] = [", "const CTR_NAMES: [&str; 24] = [")
print("ok")
