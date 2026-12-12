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
    /// Latest eviction camera and per-detail eviction distances per dimension: a queued mesh
    /// entry beyond them has left the desired set and is dropped at pop.
    evict_limit: HashMap<String, ([f64; 3], [f64; 5])>,
""")
sub(P, """            let evict_dists = evict_radii_from_active(req.active_radii);
            let mut retire_gpu = Vec::new();""", """            let evict_dists = evict_radii_from_active(req.active_radii);
            p.evict_limit.insert(dim.clone(), (req.cam, evict_dists));
            let mut retire_gpu = Vec::new();""")
sub(P, """        let mut dropped = 0usize;
        while dispatched.jobs.len() < free {
            let Some(pos) = self
                .dirty
                .get_mut(dim)
                .and_then(|q| q.pop(|_| true, &mut dropped))
            else {
                break;
            };""", """        let mut dropped = 0usize;
        // Lazy cancel, O(1) per entry at pop: drop a section that is gone from the store and
        // from the GPU (nothing to mesh or retire), or that lies beyond its detail's eviction
        // distance (eviction retires it anyway).
        let limit = self.evict_limit.get(dim).copied();
        while dispatched.jobs.len() < free {
            let (stores, meshed) = (&self.stores, &self.meshed);
            let keep = |pos: OctreeSectionPos| {
                let stored = stores.get(dim).is_some_and(|s| s.section(pos).is_some());
                if !stored {
                    return meshed.get(dim).is_some_and(|m| m.contains(&pos));
                }
                limit.is_none_or(|(cam, dists)| {
                    let r = dists[pos.detail.min(4) as usize];
                    crate::kept::horizontal_min_dist_sq(pos, cam[0], cam[2]) <= r * r
                })
            };
            let Some(pos) = self
                .dirty
                .get_mut(dim)
                .and_then(|q| q.pop(keep, &mut dropped))
            else {
                break;
            };""")
sub(P, """        self.dirty.remove(dim);
        self.meshed.remove(dim);""", """        self.dirty.remove(dim);
        self.evict_limit.remove(dim);
        self.meshed.remove(dim);""")
print("ok")
