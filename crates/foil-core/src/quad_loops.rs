use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use crate::fast_hash::{HashMap, HashSet};
use crate::mesh::{add3, dot3, norm_sq3, normalize3, scale3, sub3, PreparedMesh};
use crate::parameterize::{
    parameterize_single_disk_guarded_with_iters, parameterize_single_disk_with_iters,
    ParameterizedChart,
};
use crate::segment::{analyze_tubular_axis, cut_group_to_disks_with_seed_cuts, ChartDisk};
use crate::UnwrapConfig;

#[derive(Clone, Copy)]
pub(crate) struct HeapItem {
    pub cost: f64,
    pub id: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.id == other.id
    }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct QuadLoopGraph {
    pub poly_count: usize,
    pub face_poly: Vec<usize>,
    pub poly_areas: Vec<f64>,
    pub poly_tris: Vec<Vec<usize>>,
    pub vert_quad_edges: Vec<Vec<usize>>,
    pub edge_polys: Vec<(Option<usize>, Option<usize>)>,
    pub is_v4_quad: Vec<bool>,
    pub turn_penalty: f64,
    v4_pairs: Vec<[(usize, usize); 2]>,
}

impl QuadLoopGraph {
    pub fn build(mesh: &PreparedMesh) -> Self {
        Self::build_with_turn_penalty(mesh, 4.5)
    }

    pub fn build_with_turn_penalty(mesh: &PreparedMesh, turn_penalty: f64) -> Self {
        let mut group_to_poly: HashMap<u32, usize> =
            HashMap::with_capacity_and_hasher(mesh.faces.len(), Default::default());
        let mut face_poly = vec![0usize; mesh.faces.len()];
        let mut poly_areas = Vec::new();
        let mut poly_tris: Vec<Vec<usize>> = Vec::new();
        for (fid, &gid) in mesh.face_groups.iter().enumerate() {
            let pid = if let Some(&existing) = group_to_poly.get(&gid) {
                existing
            } else {
                let next = poly_areas.len();
                group_to_poly.insert(gid, next);
                poly_areas.push(0.0);
                poly_tris.push(Vec::with_capacity(2));
                next
            };
            face_poly[fid] = pid;
            poly_areas[pid] += mesh.face_areas[fid];
            poly_tris[pid].push(fid);
        }
        let poly_count = poly_areas.len();

        let vert_count = mesh.positions.len();
        let edge_count = mesh.edges.len();
        let mut vert_quad_edges: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
        let mut edge_polys: Vec<(Option<usize>, Option<usize>)> = vec![(None, None); edge_count];

        for (eid, edge) in mesh.edges.iter().enumerate() {
            if edge.is_locked_interior || edge.is_non_manifold {
                continue;
            }
            vert_quad_edges[edge.vertex_a].push(eid);
            vert_quad_edges[edge.vertex_b].push(eid);
            if let Some((f0, f1)) = edge.face_pair {
                edge_polys[eid] = (Some(face_poly[f0]), Some(face_poly[f1]));
            }
        }

        let mut is_v4_quad = vec![false; vert_count];
        let mut v4_pairs = vec![[(0usize, 0usize); 2]; vert_count];

        for v in 0..vert_count {
            let edges = &vert_quad_edges[v];
            if edges.len() != 4 {
                continue;
            }
            let mut valid = true;
            let mut p_sets = [[0usize; 2]; 4];
            for (i, &eid) in edges.iter().enumerate() {
                if let (Some(p0), Some(p1)) = edge_polys[eid] {
                    if p0 == p1 {
                        valid = false;
                        break;
                    }
                    p_sets[i] = [p0, p1];
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            let disjoint = |a: [usize; 2], b: [usize; 2]| -> bool {
                a[0] != b[0] && a[0] != b[1] && a[1] != b[0] && a[1] != b[1]
            };
            // Partition the 4 edges around vertex `v` into 2 opposite disjoint-polygon pairs.
            if disjoint(p_sets[0], p_sets[1]) && disjoint(p_sets[2], p_sets[3]) {
                is_v4_quad[v] = true;
                v4_pairs[v] = [(edges[0], edges[1]), (edges[2], edges[3])];
            } else if disjoint(p_sets[0], p_sets[2]) && disjoint(p_sets[1], p_sets[3]) {
                is_v4_quad[v] = true;
                v4_pairs[v] = [(edges[0], edges[2]), (edges[1], edges[3])];
            } else if disjoint(p_sets[0], p_sets[3]) && disjoint(p_sets[1], p_sets[2]) {
                is_v4_quad[v] = true;
                v4_pairs[v] = [(edges[0], edges[3]), (edges[1], edges[2])];
            }
        }

        Self {
            poly_count,
            face_poly,
            poly_areas,
            poly_tris,
            vert_quad_edges,
            edge_polys,
            is_v4_quad,
            turn_penalty: turn_penalty.clamp(0.0, 10.0),
            v4_pairs,
        }
    }

    #[inline]
    pub fn opposite_edge(&self, v: usize, eid: usize) -> Option<usize> {
        if !self.is_v4_quad[v] {
            return None;
        }
        let pairs = self.v4_pairs[v];
        if pairs[0].0 == eid {
            Some(pairs[0].1)
        } else if pairs[0].1 == eid {
            Some(pairs[0].0)
        } else if pairs[1].0 == eid {
            Some(pairs[1].1)
        } else if pairs[1].1 == eid {
            Some(pairs[1].0)
        } else {
            None
        }
    }

    #[inline]
    pub fn transition_cost(
        &self,
        mesh: &PreparedMesh,
        v: usize,
        prev_eid: usize,
        next_eid: usize,
        dir_prev: [f64; 3],
        dir_next: [f64; 3],
        next_base_cost: f64,
    ) -> f64 {
        let avg_len = 0.5 * (mesh.edges[prev_eid].length + mesh.edges[next_eid].length).max(1e-8);
        let scale = self.turn_penalty / 4.5;
        if self.opposite_edge(v, prev_eid) == Some(next_eid) {
            next_base_cost * (1.0 - 0.65 * scale.min(1.0))
        } else if self.is_v4_quad[v] {
            let turn = (1.0 - dot3(dir_prev, dir_next)).clamp(0.0, 2.0);
            next_base_cost + avg_len * scale * (6.0 + 3.0 * turn)
        } else {
            let turn = (1.0 - dot3(dir_prev, dir_next)).clamp(0.0, 2.0);
            next_base_cost + avg_len * scale * 1.5 * turn
        }
    }

    #[inline]
    pub fn transition_cost_with_crease_guard(
        &self,
        mesh: &PreparedMesh,
        v: usize,
        prev_eid: usize,
        next_eid: usize,
        dir_prev: [f64; 3],
        dir_next: [f64; 3],
        next_base_cost: f64,
        hard_crease_deg: Option<f64>,
    ) -> f64 {
        let Some(crease_deg) = hard_crease_deg else {
            return self.transition_cost(
                mesh,
                v,
                prev_eid,
                next_eid,
                dir_prev,
                dir_next,
                next_base_cost,
            );
        };
        let avg_len = 0.5 * (mesh.edges[prev_eid].length + mesh.edges[next_eid].length).max(1e-8);
        let turn = (1.0 - dot3(dir_prev, dir_next)).clamp(0.0, 2.0);
        let scale = self.turn_penalty / 4.5;
        let feature_thresh = crease_deg * 0.85;
        if mesh.edges[prev_eid].signed_dihedral_deg.abs() >= feature_thresh
            && mesh.edges[next_eid].signed_dihedral_deg.abs() >= feature_thresh
        {
            next_base_cost + avg_len * 0.5 * turn
        } else if self.opposite_edge(v, prev_eid) == Some(next_eid) {
            next_base_cost + avg_len * 2.0 * turn
        } else if self.is_v4_quad[v] {
            next_base_cost + avg_len * scale * (0.8 + 4.5 * turn)
        } else {
            next_base_cost + avg_len * scale * 4.0 * turn
        }
    }

    pub fn trace_natural_closed_loops(&self, mesh: &PreparedMesh) -> Vec<Vec<usize>> {
        let edge_count = mesh.edges.len();
        let mut visited_edge = vec![false; edge_count];
        let mut closed_loops = Vec::new();

        for seed_eid in 0..edge_count {
            if visited_edge[seed_eid] {
                continue;
            }
            let seed_edge = &mesh.edges[seed_eid];
            if seed_edge.is_locked_interior
                || seed_edge.is_boundary
                || seed_edge.is_non_manifold
                || seed_edge.is_forced_seam
            {
                continue;
            }

            let mut loop_edges = vec![seed_eid];
            let mut loop_verts = vec![seed_edge.vertex_a];
            let start_v = seed_edge.vertex_a;
            let mut cur_e = seed_eid;
            let mut cur_v = seed_edge.vertex_b;
            let mut closed = false;
            let mut aborted = false;

            while cur_v != start_v {
                loop_verts.push(cur_v);
                let Some(next_e) = self.opposite_edge(cur_v, cur_e) else {
                    aborted = true;
                    break;
                };
                if next_e == cur_e || loop_edges.len() >= 320 {
                    aborted = true;
                    break;
                }
                let next_edge = &mesh.edges[next_e];
                if next_edge.is_locked_interior
                    || next_edge.is_boundary
                    || next_edge.is_non_manifold
                    || next_edge.is_forced_seam
                {
                    aborted = true;
                    break;
                }
                let next_v = if next_edge.vertex_a == cur_v {
                    next_edge.vertex_b
                } else {
                    next_edge.vertex_a
                };
                if visited_edge[next_e] {
                    aborted = true;
                    break;
                }
                loop_edges.push(next_e);
                cur_e = next_e;
                cur_v = next_v;
                if cur_v == start_v {
                    if self.opposite_edge(start_v, cur_e) == Some(seed_eid) {
                        closed = true;
                    } else {
                        aborted = true;
                    }
                    break;
                }
            }

            for &eid in &loop_edges {
                visited_edge[eid] = true;
            }

            if !aborted && closed && loop_edges.len() >= 4 {
                let unique_v: HashSet<usize> = loop_verts.iter().copied().collect();
                if unique_v.len() == loop_edges.len() {
                    closed_loops.push(loop_edges);
                }
            }
        }

        closed_loops
    }
}

pub struct XSymmetryMap {
    pub active: bool,
    pub mirror_vert: Vec<Option<usize>>,
    pub mirror_edge: Vec<Option<usize>>,
    pub mirror_face: Vec<Option<usize>>,
    pub is_midline_edge: Vec<bool>,
}

impl XSymmetryMap {
    pub fn disabled(vert_count: usize, edge_count: usize, face_count: usize) -> Self {
        Self {
            active: false,
            mirror_vert: vec![None; vert_count],
            mirror_edge: vec![None; edge_count],
            mirror_face: vec![None; face_count],
            is_midline_edge: vec![false; edge_count],
        }
    }

    pub fn build(mesh: &PreparedMesh, enabled: bool) -> Self {
        let vert_count = mesh.positions.len();
        let edge_count = mesh.edges.len();
        let face_count = mesh.faces.len();
        if !enabled || vert_count == 0 || edge_count == 0 {
            return Self::disabled(vert_count, edge_count, face_count);
        }

        let mut min_pt = [f64::INFINITY; 3];
        let mut max_pt = [f64::NEG_INFINITY; 3];
        for &p in &mesh.positions {
            for a in 0..3 {
                min_pt[a] = min_pt[a].min(p[a]);
                max_pt[a] = max_pt[a].max(p[a]);
            }
        }
        let diag = norm_sq3(sub3(max_pt, min_pt)).sqrt();
        if diag <= 1e-12 {
            return Self::disabled(vert_count, edge_count, face_count);
        }

        let mut lens: Vec<f64> = mesh
            .edges
            .iter()
            .filter(|e| !e.is_locked_interior && e.length > 1e-10)
            .map(|e| e.length)
            .collect();
        lens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let med_el = if lens.is_empty() {
            diag * 1e-2
        } else {
            lens[lens.len() / 2]
        };
        let x_center = 0.5 * (min_pt[0] + max_pt[0]);
        let plane_eps = (0.004 * diag).min(0.25 * med_el).max(1e-5);
        let tol = (0.008 * diag).max(0.45 * med_el).max(1e-4);
        let tol_sq = tol * tol;
        let quant = tol.max(1e-4);

        let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::default();
        for (v, &p) in mesh.positions.iter().enumerate() {
            let px = p[0] - x_center;
            let key = (
                (px / quant).round() as i64,
                (p[1] / quant).round() as i64,
                (p[2] / quant).round() as i64,
            );
            buckets.entry(key).or_default().push(v);
        }

        let mut raw_mirror_v = vec![None; vert_count];
        for (v, &p) in mesh.positions.iter().enumerate() {
            let px = p[0] - x_center;
            if px.abs() <= plane_eps {
                raw_mirror_v[v] = Some(v);
                continue;
            }
            let target = [-px, p[1], p[2]];
            let bx = (target[0] / quant).round() as i64;
            let by = (target[1] / quant).round() as i64;
            let bz = (target[2] / quant).round() as i64;
            let mut best: Option<(usize, f64)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(cands) = buckets.get(&(bx + dx, by + dy, bz + dz)) {
                            for &u in cands {
                                let q = mesh.positions[u];
                                let qx = q[0] - x_center;
                                let d2 = (qx - target[0]).powi(2)
                                    + (q[1] - target[1]).powi(2)
                                    + (q[2] - target[2]).powi(2);
                                if d2 <= tol_sq && best.is_none_or(|b| d2 < b.1) {
                                    best = Some((u, d2));
                                }
                            }
                        }
                    }
                }
            }
            raw_mirror_v[v] = best.map(|(u, _)| u);
        }

        // Keep strictly reciprocal mirror pairings.
        let mut mirror_vert = vec![None; vert_count];
        for v in 0..vert_count {
            if let Some(u) = raw_mirror_v[v] {
                if raw_mirror_v[u] == Some(v) {
                    mirror_vert[v] = Some(u);
                }
            }
        }

        let mut edge_by_verts: HashMap<(usize, usize), usize> =
            HashMap::with_capacity_and_hasher(edge_count, Default::default());
        for (eid, edge) in mesh.edges.iter().enumerate() {
            let k = if edge.vertex_a < edge.vertex_b {
                (edge.vertex_a, edge.vertex_b)
            } else {
                (edge.vertex_b, edge.vertex_a)
            };
            edge_by_verts.insert(k, eid);
        }

        let mut mirror_edge = vec![None; edge_count];
        let mut is_midline_edge = vec![false; edge_count];
        let mut total_non_diag = 0usize;
        let mut matched_non_diag = 0usize;

        for (eid, edge) in mesh.edges.iter().enumerate() {
            if !edge.is_locked_interior {
                total_non_diag += 1;
            }
            let (Some(ma), Some(mb)) = (mirror_vert[edge.vertex_a], mirror_vert[edge.vertex_b]) else {
                continue;
            };
            let k = if ma < mb { (ma, mb) } else { (mb, ma) };
            if let Some(&meid) = edge_by_verts.get(&k) {
                mirror_edge[eid] = Some(meid);
                if !edge.is_locked_interior {
                    matched_non_diag += 1;
                }
                if meid == eid && ma == edge.vertex_a && mb == edge.vertex_b {
                    is_midline_edge[eid] = true;
                }
            }
        }

        let mut face_by_sorted: HashMap<[usize; 3], usize> =
            HashMap::with_capacity_and_hasher(face_count, Default::default());
        for (fid, &tri) in mesh.faces.iter().enumerate() {
            let mut key = tri;
            key.sort_unstable();
            face_by_sorted.insert(key, fid);
        }
        let mut mirror_face = vec![None; face_count];
        for (fid, &tri) in mesh.faces.iter().enumerate() {
            let (Some(m0), Some(m1), Some(m2)) =
                (mirror_vert[tri[0]], mirror_vert[tri[1]], mirror_vert[tri[2]])
            else {
                continue;
            };
            let mut key = [m0, m1, m2];
            key.sort_unstable();
            if let Some(&mfid) = face_by_sorted.get(&key) {
                mirror_face[fid] = Some(mfid);
            }
        }

        let active = total_non_diag > 0 && matched_non_diag * 4 >= total_non_diag * 3;
        Self {
            active,
            mirror_vert,
            mirror_edge,
            mirror_face,
            is_midline_edge,
        }
    }

    pub fn symmetrize_scalar_verts(&self, vals: &mut [f64]) {
        if !self.active {
            return;
        }
        for v in 0..vals.len() {
            if let Some(mv) = self.mirror_vert[v] {
                if v < mv {
                    let avg = 0.5 * (vals[v] + vals[mv]);
                    vals[v] = avg;
                    vals[mv] = avg;
                }
            }
        }
    }

    pub fn symmetrize_scalar_edges(&self, vals: &mut [f64]) {
        if !self.active {
            return;
        }
        for e in 0..vals.len() {
            if let Some(me) = self.mirror_edge[e] {
                if e < me {
                    let avg = 0.5 * (vals[e] + vals[me]);
                    vals[e] = avg;
                    vals[me] = avg;
                }
            }
        }
    }

    pub fn mirror_edge_set(&self, edges: &[usize]) -> Option<Vec<usize>> {
        if !self.active {
            return None;
        }
        let mut out = Vec::with_capacity(edges.len());
        for &eid in edges {
            let me = self.mirror_edge[eid]?;
            out.push(me);
        }
        Some(out)
    }
}

pub(crate) fn verify_simple_closed_cycle(mesh: &PreparedMesh, edges: &[usize]) -> bool {
    if edges.len() < 4 {
        return false;
    }
    let mut unique_e: HashSet<usize> =
        HashSet::with_capacity_and_hasher(edges.len(), Default::default());
    let mut deg: HashMap<usize, usize> = HashMap::default();
    for &eid in edges {
        if !unique_e.insert(eid) {
            return false;
        }
        let e = &mesh.edges[eid];
        *deg.entry(e.vertex_a).or_default() += 1;
        *deg.entry(e.vertex_b).or_default() += 1;
    }
    deg.len() == edges.len() && deg.values().all(|&d| d == 2)
}

/// Finds a straight quad-loop-aligned path between `source_verts` and `target_verts` within a set
/// of valid interior edges, strictly forbidding quad diagonals and penalizing valence-4 turns.
pub(crate) fn find_quad_loop_cut_path(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    valid_interior_edges: &HashSet<usize>,
    edge_vis: &[f64],
    cut_costs: &[f64],
    source_verts: &HashSet<usize>,
    target_verts: &HashSet<usize>,
    bias_midline_bonus: Option<&XSymmetryMap>,
) -> Option<Vec<usize>> {
    if source_verts.is_empty() || target_verts.is_empty() || valid_interior_edges.is_empty() {
        return None;
    }

    #[derive(Clone, Copy)]
    struct DirStep {
        from_v: usize,
        to_v: usize,
        eid: usize,
        base_cost: f64,
        dir: [f64; 3],
    }

    let mut steps: Vec<DirStep> = Vec::with_capacity(valid_interior_edges.len() * 2);
    let mut out_steps: HashMap<usize, Vec<usize>> = HashMap::default();

    for &eid in valid_interior_edges {
        let edge = &mesh.edges[eid];
        if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold {
            continue;
        }
        let (dir_ab, len) =
            normalize3(sub3(mesh.positions[edge.vertex_b], mesh.positions[edge.vertex_a]));
        if len <= 1e-12 {
            continue;
        }
        let vis_norm = edge_vis[eid].clamp(0.0, 1.0);
        let mid_mult = if let Some(sym) = bias_midline_bonus {
            if sym.is_midline_edge[eid] {
                0.45
            } else {
                1.0
            }
        } else {
            1.0
        };
        let base_cost = len
            * (0.25 + 0.75 * vis_norm)
            * (cut_costs[eid] / len.max(1e-8)).clamp(0.25, 1.8)
            * mid_mult
            * edge.seam_cost_mult;

        let ab = steps.len();
        steps.push(DirStep {
            from_v: edge.vertex_a,
            to_v: edge.vertex_b,
            eid,
            base_cost,
            dir: dir_ab,
        });
        out_steps.entry(edge.vertex_a).or_default().push(ab);

        let ba = steps.len();
        steps.push(DirStep {
            from_v: edge.vertex_b,
            to_v: edge.vertex_a,
            eid,
            base_cost,
            dir: scale3(dir_ab, -1.0),
        });
        out_steps.entry(edge.vertex_b).or_default().push(ba);
    }

    if steps.is_empty() {
        return None;
    }

    let mut dist = vec![f64::INFINITY; steps.len()];
    let mut parent = vec![usize::MAX; steps.len()];
    let mut heap = BinaryHeap::new();

    for &src in source_verts {
        let Some(outs) = out_steps.get(&src) else {
            continue;
        };
        for &si in outs {
            let nxt = steps[si].to_v;
            if source_verts.contains(&nxt) && !target_verts.contains(&nxt) {
                continue;
            }
            let c0 = steps[si].base_cost;
            if c0 < dist[si] {
                dist[si] = c0;
                heap.push(HeapItem { cost: c0, id: si });
            }
        }
    }

    let mut goal = None;
    while let Some(HeapItem { cost, id: si }) = heap.pop() {
        if cost > dist[si] {
            continue;
        }
        let cur = steps[si];
        if target_verts.contains(&cur.to_v) {
            goal = Some(si);
            break;
        }
        let Some(outs) = out_steps.get(&cur.to_v) else {
            continue;
        };
        for &nsi in outs {
            let nxt = steps[nsi];
            if nxt.to_v == cur.from_v || nxt.eid == cur.eid {
                continue;
            }
            if source_verts.contains(&nxt.to_v) && !target_verts.contains(&nxt.to_v) {
                continue;
            }
            let step_cost = quad_graph.transition_cost(
                mesh,
                cur.to_v,
                cur.eid,
                nxt.eid,
                cur.dir,
                nxt.dir,
                nxt.base_cost,
            );
            let cand = cost + step_cost;
            if cand < dist[nsi] {
                dist[nsi] = cand;
                parent[nsi] = si;
                heap.push(HeapItem { cost: cand, id: nsi });
            }
        }
    }

    let mut cur = goal?;
    let mut path = Vec::new();
    while cur != usize::MAX {
        path.push(steps[cur].eid);
        cur = parent[cur];
    }
    path.reverse();
    Some(path)
}

pub(crate) fn region_boundary_loops(
    mesh: &PreparedMesh,
    region_faces: &[usize],
    region_set: &HashSet<usize>,
    cut_edges: &HashSet<usize>,
) -> (HashSet<usize>, Vec<Vec<usize>>) {
    let mut bnd_next: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut interior_edges: HashSet<usize> = HashSet::default();

    for &fid in region_faces {
        let tri = mesh.faces[fid];
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let eid = mesh.face_edge_indices[fid][corner];
            let edge = &mesh.edges[eid];
            let is_cut = edge.is_boundary
                || edge.is_non_manifold
                || cut_edges.contains(&eid)
                || mesh.face_neighbors[fid][corner].is_none_or(|n| !region_set.contains(&n));
            if is_cut {
                bnd_next.entry(va).or_default().push(vb);
            } else if !edge.is_locked_interior {
                interior_edges.insert(eid);
            }
        }
    }

    let mut visited: HashSet<usize> = HashSet::default();
    let mut starts: Vec<usize> = bnd_next.keys().copied().collect();
    starts.sort_unstable();
    let mut loops = Vec::new();
    for s in starts {
        if visited.contains(&s) {
            continue;
        }
        let mut lp = Vec::new();
        let mut cur = s;
        while visited.insert(cur) {
            lp.push(cur);
            if let Some(nxts) = bnd_next.get(&cur) {
                if let Some(&nxt) = nxts.iter().find(|&&nv| !visited.contains(&nv)) {
                    cur = nxt;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if lp.len() >= 3 {
            loops.push(lp);
        }
    }

    (interior_edges, loops)
}

/// Selects straight, low-visibility quad-loop meridian cuts inside a connected region.
pub(crate) fn select_organic_meridian_cuts(
    mesh: &PreparedMesh,
    r_faces: &[usize],
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    sym_vis: &[f64],
    sym_costs: &[f64],
    boundary_cuts: &HashSet<usize>,
    is_self_sym_region: bool,
) -> Vec<usize> {
    if r_faces.len() < 4 {
        return Vec::new();
    }
    let r_set: HashSet<usize> = r_faces.iter().copied().collect();
    let (interior_edges, mut bnd_loops) =
        region_boundary_loops(mesh, r_faces, &r_set, boundary_cuts);

    // Build vertex->min visibility lookup for hidden seam preference.
    let mut vert_min_vis: HashMap<usize, f64> = HashMap::default();
    for &eid in &interior_edges {
        let e = &mesh.edges[eid];
        let v = sym_vis[eid];
        vert_min_vis
            .entry(e.vertex_a)
            .and_modify(|cur| *cur = cur.min(v))
            .or_insert(v);
        vert_min_vis
            .entry(e.vertex_b)
            .and_modify(|cur| *cur = cur.min(v))
            .or_insert(v);
    }

    let mut chosen_cuts: Vec<usize> = Vec::new();
    let mut working_interior = interior_edges;

    if bnd_loops.len() >= 2 {
        // Cylindrical sleeves or torso with multiple joint rings: connect rings with straight
        // hidden quad-loop chords until reduced to a single boundary loop.
        if is_self_sym_region && bnd_loops.len() >= 3 {
            // Full coronal seam along lateral ribs/shoulders (+ optional crotch bridge) so the
            // torso cleanly separates into Front chest/belly & Back panels with zero chest cuts.
            let mut max_rx = 1e-4f64;
            let mut min_rz = f64::INFINITY;
            let mut max_rz = f64::NEG_INFINITY;
            for &eid in &working_interior {
                let mid = mesh.edges[eid].midpoint;
                max_rx = max_rx.max(mid[0].abs());
                min_rz = min_rz.min(mid[2]);
                max_rz = max_rz.max(mid[2]);
            }
            let z_span = (max_rz - min_rz).max(1e-4);

            let mut lateral_costs = sym_costs.to_vec();
            let mut crotch_costs = sym_costs.to_vec();
            for &eid in &working_interior {
                let mid = mesh.edges[eid].midpoint;
                let lat_factor = 1.0 - 0.40 * (mid[0].abs() / max_rx).clamp(0.0, 1.0);
                lateral_costs[eid] *= lat_factor;
                let low_factor = 0.35 + 1.25 * ((mid[2] - min_rz) / z_span).clamp(0.0, 1.0);
                crotch_costs[eid] *= low_factor;
            }

            let loop_centroids: Vec<[f64; 3]> = bnd_loops
                .iter()
                .map(|lp| {
                    let inv = 1.0 / lp.len().max(1) as f64;
                    let mut sum = [0.0; 3];
                    for &v in lp {
                        sum = add3(sum, mesh.positions[v]);
                    }
                    scale3(sum, inv)
                })
                .collect();
            let mut pos_rings: Vec<usize> = (0..bnd_loops.len())
                .filter(|&i| loop_centroids[i][0] > 0.025)
                .collect();
            pos_rings.sort_by(|&a, &b| {
                loop_centroids[b][2]
                    .partial_cmp(&loop_centroids[a][2])
                    .unwrap_or(Ordering::Equal)
            });
            let mut mid_rings: Vec<usize> = (0..bnd_loops.len())
                .filter(|&i| loop_centroids[i][0].abs() <= 0.025)
                .collect();
            mid_rings.sort_by(|&a, &b| {
                loop_centroids[b][2]
                    .partial_cmp(&loop_centroids[a][2])
                    .unwrap_or(Ordering::Equal)
            });

            let add_mirrored_path = |path: Vec<usize>,
                                     chosen: &mut Vec<usize>,
                                     work: &mut HashSet<usize>| {
                for eid in path {
                    if work.remove(&eid) {
                        chosen.push(eid);
                    }
                    if let Some(me) = sym.mirror_edge[eid] {
                        if work.remove(&me) {
                            chosen.push(me);
                        }
                    }
                }
            };

            // 1. +X Shoulder <-> +X Hip (and mirror to -X)
            for pair in pos_rings.windows(2) {
                let s_set: HashSet<usize> = bnd_loops[pair[0]].iter().copied().collect();
                let t_set: HashSet<usize> = bnd_loops[pair[1]].iter().copied().collect();
                if let Some(path) = find_quad_loop_cut_path(
                    mesh,
                    quad_graph,
                    &working_interior,
                    sym_vis,
                    &lateral_costs,
                    &s_set,
                    &t_set,
                    None,
                ) {
                    add_mirrored_path(path, &mut chosen_cuts, &mut working_interior);
                }
            }
            // 2. Top mid ring (Neck) <-> highest +X ring (Shoulder) (mirrored to -X)
            if let (Some(&top_mid), Some(&top_pos)) = (mid_rings.first(), pos_rings.first()) {
                let s_set: HashSet<usize> = bnd_loops[top_mid].iter().copied().collect();
                let t_set: HashSet<usize> = bnd_loops[top_pos].iter().copied().collect();
                if let Some(path) = find_quad_loop_cut_path(
                    mesh,
                    quad_graph,
                    &working_interior,
                    sym_vis,
                    &lateral_costs,
                    &s_set,
                    &t_set,
                    None,
                ) {
                    add_mirrored_path(path, &mut chosen_cuts, &mut working_interior);
                }
            }
            // 3. Bottom mid ring (Waist) <-> lowest +X ring (mirrored to -X), OR +X Hip <-> -X Hip via crotch
            if mid_rings.len() >= 2 {
                if let (Some(&bot_mid), Some(&bot_pos)) = (mid_rings.last(), pos_rings.last()) {
                    let s_set: HashSet<usize> = bnd_loops[bot_pos].iter().copied().collect();
                    let t_set: HashSet<usize> = bnd_loops[bot_mid].iter().copied().collect();
                    if let Some(path) = find_quad_loop_cut_path(
                        mesh,
                        quad_graph,
                        &working_interior,
                        sym_vis,
                        &lateral_costs,
                        &s_set,
                        &t_set,
                        None,
                    ) {
                        add_mirrored_path(path, &mut chosen_cuts, &mut working_interior);
                    }
                }
            } else if let Some(&bot_pos) = pos_rings.last() {
                let neg_partner = (0..bnd_loops.len())
                    .filter(|&i| loop_centroids[i][0] < -0.025)
                    .min_by(|&a, &b| {
                        let da = (loop_centroids[a][2] - loop_centroids[bot_pos][2]).abs();
                        let db = (loop_centroids[b][2] - loop_centroids[bot_pos][2]).abs();
                        da.partial_cmp(&db).unwrap_or(Ordering::Equal)
                    });
                if let Some(bot_neg) = neg_partner {
                    let s_set: HashSet<usize> = bnd_loops[bot_pos].iter().copied().collect();
                    let t_set: HashSet<usize> = bnd_loops[bot_neg].iter().copied().collect();
                    if let Some(path) = find_quad_loop_cut_path(
                        mesh,
                        quad_graph,
                        &working_interior,
                        sym_vis,
                        &crotch_costs,
                        &s_set,
                        &t_set,
                        None,
                    ) {
                        add_mirrored_path(path, &mut chosen_cuts, &mut working_interior);
                    }
                }
            }
        } else {
            while bnd_loops.len() >= 2 {
                let src_set: HashSet<usize> = bnd_loops[0].iter().copied().collect();
                let tgt_set: HashSet<usize> = bnd_loops[1..]
                    .iter()
                    .flat_map(|lp| lp.iter().copied())
                    .collect();
                let bias_mid = if is_self_sym_region { Some(sym) } else { None };
                let Some(path) = find_quad_loop_cut_path(
                    mesh,
                    quad_graph,
                    &working_interior,
                    sym_vis,
                    sym_costs,
                    &src_set,
                    &tgt_set,
                    bias_mid,
                ) else {
                    break;
                };
                if path.is_empty() {
                    break;
                }
                let mut path_verts = HashSet::default();
                for &eid in &path {
                    chosen_cuts.push(eid);
                    working_interior.remove(&eid);
                    path_verts.insert(mesh.edges[eid].vertex_a);
                    path_verts.insert(mesh.edges[eid].vertex_b);
                }
                let mut merged_idx = None;
                for li in 1..bnd_loops.len() {
                    if bnd_loops[li].iter().any(|v| path_verts.contains(v)) {
                        merged_idx = Some(li);
                        break;
                    }
                }
                if let Some(mi) = merged_idx {
                    let moved = bnd_loops.swap_remove(mi);
                    bnd_loops[0].extend(moved);
                    bnd_loops[0].extend(path_verts);
                } else {
                    break;
                }
            }
        }
    } else if bnd_loops.len() == 1 {
        let bnd_set: HashSet<usize> = bnd_loops[0].iter().copied().collect();

        if is_self_sym_region {
            let tub_opt = analyze_tubular_axis(mesh, r_faces);
            let is_elongated_tail =
                tub_opt.is_some_and(|t| t.height_to_radius >= 1.35 && t.wrap_frac >= 0.65);

            let mut reg_adj: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
            let mut reg_verts: Vec<usize> = Vec::new();
            let mut seen_rv: HashSet<usize> = HashSet::default();
            for &fid in r_faces {
                for &v in &mesh.faces[fid] {
                    if seen_rv.insert(v) {
                        reg_verts.push(v);
                    }
                }
            }
            for &eid in &working_interior {
                let e = &mesh.edges[eid];
                reg_adj
                    .entry(e.vertex_a)
                    .or_default()
                    .push((e.vertex_b, e.length.max(1e-8)));
                reg_adj
                    .entry(e.vertex_b)
                    .or_default()
                    .push((e.vertex_a, e.length.max(1e-8)));
            }

            let detail_score = |bv: usize| -> f64 {
                let pb = mesh.positions[bv];
                let mut near_tight = 0usize;
                let mut near_mid = 0usize;
                for &rv in &reg_verts {
                    let d2 = norm_sq3(sub3(mesh.positions[rv], pb));
                    if d2 <= 0.06 * 0.06 {
                        near_tight += 1;
                    }
                    if d2 <= 0.14 * 0.14 {
                        near_mid += 1;
                    }
                }
                let vis = vert_min_vis.get(&bv).copied().unwrap_or(1.0);
                near_tight as f64 * 2.0 + near_mid as f64 * 0.4 + 10.0 * vis
            };

            let mut near_x_bnd: Vec<usize> = bnd_loops[0]
                .iter()
                .copied()
                .filter(|&v| mesh.positions[v][0].abs() <= 0.03)
                .collect();
            if near_x_bnd.is_empty() {
                if let Some(&closest) = bnd_loops[0].iter().min_by(|&&a, &&b| {
                    mesh.positions[a][0]
                        .abs()
                        .partial_cmp(&mesh.positions[b][0].abs())
                        .unwrap_or(Ordering::Equal)
                }) {
                    near_x_bnd.push(closest);
                }
            }

            let start_bnd_opt = if is_elongated_tail {
                near_x_bnd.iter().copied().min_by(|&a, &b| {
                    let va = vert_min_vis.get(&a).copied().unwrap_or(1.0);
                    let vb = vert_min_vis.get(&b).copied().unwrap_or(1.0);
                    va.partial_cmp(&vb).unwrap_or(Ordering::Equal)
                })
            } else {
                near_x_bnd.iter().copied().min_by(|&a, &b| {
                    detail_score(a)
                        .partial_cmp(&detail_score(b))
                        .unwrap_or(Ordering::Equal)
                })
            };

            if let Some(start_bnd) = start_bnd_opt {
                let mut dist_map: HashMap<usize, f64> = HashMap::default();
                let mut heap = BinaryHeap::new();
                dist_map.insert(start_bnd, 0.0);
                heap.push(HeapItem {
                    cost: 0.0,
                    id: start_bnd,
                });
                while let Some(HeapItem { cost, id: u }) = heap.pop() {
                    if cost > dist_map.get(&u).copied().unwrap_or(f64::INFINITY) {
                        continue;
                    }
                    if let Some(nxts) = reg_adj.get(&u) {
                        for &(w, wlen) in nxts {
                            let cand = cost + wlen;
                            if cand < dist_map.get(&w).copied().unwrap_or(f64::INFINITY) {
                                dist_map.insert(w, cand);
                                heap.push(HeapItem { cost: cand, id: w });
                            }
                        }
                    }
                }

                let far_mid_opt = dist_map
                    .iter()
                    .filter(|(&v, _)| !bnd_set.contains(&v) && mesh.positions[v][0].abs() <= 0.03)
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
                    .map(|(&v, _)| v);

                if let Some(far_mid) = far_mid_opt {
                    let s_set: HashSet<usize> = [start_bnd].into_iter().collect();
                    let t_set: HashSet<usize> = [far_mid].into_iter().collect();
                    if let Some(path) = find_quad_loop_cut_path(
                        mesh,
                        quad_graph,
                        &working_interior,
                        sym_vis,
                        sym_costs,
                        &s_set,
                        &t_set,
                        Some(sym),
                    ) {
                        if path.len() >= 4 {
                            let pct = if is_elongated_tail { 86 } else { 72 };
                            let take_len = ((path.len() * pct) / 100)
                                .max(3)
                                .min(path.len().saturating_sub(1));
                            chosen_cuts.extend_from_slice(&path[..take_len]);
                        }
                    }
                }
            }
        } else if let Some(tub) = analyze_tubular_axis(mesh, r_faces) {
            if tub.height_to_radius >= 0.85 && tub.wrap_frac >= 0.65 {
                let mut adj: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
                for &eid in &working_interior {
                    let e = &mesh.edges[eid];
                    adj.entry(e.vertex_a)
                        .or_default()
                        .push((e.vertex_b, e.length.max(1e-8)));
                    adj.entry(e.vertex_b)
                        .or_default()
                        .push((e.vertex_a, e.length.max(1e-8)));
                }
                let mut dist_bnd: HashMap<usize, f64> = HashMap::default();
                let mut heap = BinaryHeap::new();
                for &bv in &bnd_loops[0] {
                    dist_bnd.insert(bv, 0.0);
                    heap.push(HeapItem { cost: 0.0, id: bv });
                }
                while let Some(HeapItem { cost, id: u }) = heap.pop() {
                    if cost > dist_bnd.get(&u).copied().unwrap_or(f64::INFINITY) {
                        continue;
                    }
                    if let Some(outs) = adj.get(&u) {
                        for &(w, wlen) in outs {
                            let cand = cost + wlen;
                            if cand < dist_bnd.get(&w).copied().unwrap_or(f64::INFINITY) {
                                dist_bnd.insert(w, cand);
                                heap.push(HeapItem { cost: cand, id: w });
                            }
                        }
                    }
                }
                if let Some((&tip_v, _)) = dist_bnd
                    .iter()
                    .filter(|(&v, _)| !bnd_set.contains(&v))
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
                {
                    let tgt_set: HashSet<usize> = [tip_v].into_iter().collect();
                    if let Some(path) = find_quad_loop_cut_path(
                        mesh,
                        quad_graph,
                        &working_interior,
                        sym_vis,
                        sym_costs,
                        &bnd_set,
                        &tgt_set,
                        None,
                    ) {
                        let take_len = ((path.len() * 84) / 100).max(1);
                        chosen_cuts.extend_from_slice(&path[..take_len.min(path.len())]);
                    }
                }
            }
        }
    } else if is_self_sym_region {
        // Completely closed self-symmetric body (`target_islands == 1` or unsegmented blob):
        // seed partial hidden X=0 midline cut so SLIM opens symmetrically without chest seams.
        let mut mid_edges: Vec<usize> = working_interior
            .iter()
            .copied()
            .filter(|&eid| sym.is_midline_edge[eid])
            .collect();
        mid_edges.sort_by(|&a, &b| {
            sym_vis[a]
                .partial_cmp(&sym_vis[b])
                .unwrap_or(Ordering::Equal)
        });
        let take = (mid_edges.len() * 2 / 3).max(mid_edges.len().min(4));
        chosen_cuts.extend(mid_edges.into_iter().take(take));
    }

    chosen_cuts
}

fn is_faces_self_symmetric(faces: &[usize], sym: &XSymmetryMap) -> bool {
    if !sym.active || faces.is_empty() {
        return false;
    }
    let fset: HashSet<usize> = faces.iter().copied().collect();
    let hits = faces
        .iter()
        .filter(|&&f| sym.mirror_face[f].is_some_and(|mf| fset.contains(&mf)))
        .count();
    hits * 2 >= faces.len()
}

/// Opens a chart/region face set into disk(s) with straight quad-loop meridians.
pub(crate) fn open_organic_region_to_disks(
    mesh: &PreparedMesh,
    faces: &[usize],
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    edge_vis: &[f64],
    cut_costs: &[f64],
    depth: usize,
) -> (Vec<ChartDisk>, Vec<usize>) {
    let mut forced_cuts = HashSet::default();
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_forced_seam && !edge.is_locked_interior {
            forced_cuts.insert(eid);
        }
    }
    let is_self_sym = is_faces_self_symmetric(faces, sym);
    let mut sym_vis = edge_vis.to_vec();
    let mut sym_costs = cut_costs.to_vec();
    sym.symmetrize_scalar_edges(&mut sym_vis);
    sym.symmetrize_scalar_edges(&mut sym_costs);

    let chosen_cuts = select_organic_meridian_cuts(
        mesh,
        faces,
        quad_graph,
        sym,
        &sym_vis,
        &sym_costs,
        &forced_cuts,
        is_self_sym,
    );
    let seed_set: HashSet<usize> = chosen_cuts.iter().copied().collect();
    let disks = cut_group_to_disks_with_seed_cuts(mesh, faces, &sym_costs, &seed_set, depth);
    (disks, chosen_cuts)
}

/// Checks whether a closed tip chart (`ring_count == 1`) flares radially wider than its attachment ring.
fn closed_tip_flares_beyond_ring(
    mesh: &PreparedMesh,
    tip_faces: &[usize],
    shared_verts: &HashSet<usize>,
    ring_r: f64,
) -> bool {
    if shared_verts.is_empty() || ring_r <= 1e-8 {
        return true;
    }
    let tip_fset: HashSet<usize> = tip_faces.iter().copied().collect();
    let mut adj: HashMap<usize, Vec<(usize, f64)>> = HashMap::default();
    let mut tip_verts: Vec<usize> = Vec::new();
    let mut seen_v: HashSet<usize> = HashSet::default();

    for &fid in tip_faces {
        let tri = mesh.faces[fid];
        for &v in &tri {
            if seen_v.insert(v) {
                tip_verts.push(v);
            }
        }
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[fid][corner];
            let edge = &mesh.edges[eid];
            if edge.is_locked_interior {
                continue;
            }
            if mesh.face_neighbors[fid][corner].is_none_or(|n| !tip_fset.contains(&n))
                && !shared_verts.contains(&edge.vertex_a)
                && !shared_verts.contains(&edge.vertex_b)
            {
                continue;
            }
            let len = edge.length.max(1e-8);
            adj.entry(edge.vertex_a)
                .or_default()
                .push((edge.vertex_b, len));
            adj.entry(edge.vertex_b)
                .or_default()
                .push((edge.vertex_a, len));
        }
    }

    let mut dist: HashMap<usize, f64> = HashMap::default();
    let mut heap = BinaryHeap::new();
    for &sv in shared_verts {
        dist.insert(sv, 0.0);
        heap.push(HeapItem { cost: 0.0, id: sv });
    }
    let mut max_d = 0.0f64;
    while let Some(HeapItem { cost, id: u }) = heap.pop() {
        if cost > dist.get(&u).copied().unwrap_or(f64::INFINITY) {
            continue;
        }
        max_d = max_d.max(cost);
        if let Some(outs) = adj.get(&u) {
            for &(w, wlen) in outs {
                let cand = cost + wlen;
                if cand < dist.get(&w).copied().unwrap_or(f64::INFINITY) {
                    dist.insert(w, cand);
                    heap.push(HeapItem { cost: cand, id: w });
                }
            }
        }
    }
    if max_d <= 1e-8 {
        return true;
    }

    const SLICE_BINS: usize = 6;
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); SLICE_BINS];
    for &v in &tip_verts {
        let Some(&dv) = dist.get(&v) else {
            continue;
        };
        if dv <= 1e-8 {
            continue;
        }
        let b = (((dv / max_d) * SLICE_BINS as f64).floor() as usize).min(SLICE_BINS - 1);
        bins[b].push(v);
    }

    for vs in bins {
        if vs.len() < 4 {
            continue;
        }
        let mut c = [0.0f64; 3];
        for &v in &vs {
            c = add3(c, mesh.positions[v]);
        }
        c = scale3(c, 1.0 / vs.len() as f64);
        let mean_r = vs
            .iter()
            .map(|&v| norm_sq3(sub3(mesh.positions[v], c)).sqrt())
            .sum::<f64>()
            / vs.len() as f64;
        if mean_r > 1.24 * ring_r {
            return true;
        }
    }

    false
}

/// Post-segmentation coaxial tube merge pass: merges adjacent non-branching tubular sleeves
/// (and optionally non-flaring closed tips in Organic mode) sharing a closed ring seam whenever
/// the merged sleeve unrolls cleanly with straight quad-loop meridian cuts under SLIM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_coaxial_tube_charts(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    edge_vis: &[f64],
    cut_costs: &[f64],
    config: &UnwrapConfig,
    max_ring_crease_deg: Option<f64>,
    allow_closed_tip_merge: bool,
) -> usize {
    if charts.len() < 2 {
        return 0;
    }

    let mut sym_vis = edge_vis.to_vec();
    let mut sym_costs = cut_costs.to_vec();
    sym.symmetrize_scalar_edges(&mut sym_vis);
    sym.symmetrize_scalar_edges(&mut sym_costs);

    let merge_scale = config.max_merge_stretch.clamp(1.5, 12.0) / 3.8;
    let (base_mean, base_p95) = if max_ring_crease_deg.is_some() {
        (2.45, 3.8)
    } else {
        match config.seam_bias {
            0 => (2.5, 4.0),
            2 => (3.8, 6.5),
            _ => (3.1, 5.2),
        }
    };
    let (sd_mean_cap, sd_p95_cap) = (base_mean * merge_scale, base_p95 * merge_scale);
    let trial_iters = config.slim_iters.min(10);

    let mut active = vec![true; charts.len()];
    let mut modified = vec![false; charts.len()];
    let mut active_chart_count = charts.len();
    let mut face_to_chart = vec![usize::MAX; mesh.faces.len()];
    for (cid, chart) in charts.iter().enumerate() {
        for &fid in &chart.disk.global_faces {
            face_to_chart[fid] = cid;
        }
    }

    let mut rejected_pairs: HashSet<(usize, usize)> = HashSet::default();
    let mut total_merged = 0usize;

    for _round in 0..64 {
        // 1. Count true region-level boundary rings per chart (ignoring internal meridian slits).
        let mut ring_count = vec![0usize; charts.len()];
        for cid in 0..charts.len() {
            if !active[cid] {
                continue;
            }
            let mut bnd_adj: HashMap<usize, Vec<usize>> = HashMap::default();
            let mut seen_e: HashSet<usize> = HashSet::default();
            for &fid in &charts[cid].disk.global_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[fid][corner];
                    let edge = &mesh.edges[eid];
                    let is_ext_bnd = edge.is_boundary
                        || edge.is_non_manifold
                        || edge.is_forced_seam
                        || mesh.face_neighbors[fid][corner]
                            .is_none_or(|nf| face_to_chart[nf] != cid);
                    if is_ext_bnd && seen_e.insert(eid) {
                        bnd_adj.entry(edge.vertex_a).or_default().push(edge.vertex_b);
                        bnd_adj.entry(edge.vertex_b).or_default().push(edge.vertex_a);
                    }
                }
            }
            let mut visited_v: HashSet<usize> = HashSet::default();
            let mut rings = 0usize;
            for &sv in bnd_adj.keys() {
                if !visited_v.insert(sv) {
                    continue;
                }
                rings += 1;
                let mut q = VecDeque::new();
                q.push_back(sv);
                while let Some(u) = q.pop_front() {
                    if let Some(nxts) = bnd_adj.get(&u) {
                        for &w in nxts {
                            if visited_v.insert(w) {
                                q.push_back(w);
                            }
                        }
                    }
                }
            }
            ring_count[cid] = rings;
        }

        // 2. Pair symmetric twin charts.
        let mut twin_of = vec![None; charts.len()];
        if sym.active {
            for cid in 0..charts.len() {
                if !active[cid] || twin_of[cid].is_some() {
                    continue;
                }
                let gfaces = &charts[cid].disk.global_faces;
                let mut votes: HashMap<usize, usize> = HashMap::default();
                for &fid in gfaces {
                    if let Some(mf) = sym.mirror_face[fid] {
                        let oc = face_to_chart[mf];
                        if oc < charts.len() && active[oc] && oc != cid {
                            *votes.entry(oc).or_default() += 1;
                        }
                    }
                }
                if let Some((&tid, &hits)) = votes.iter().max_by_key(|&(_, &c)| c) {
                    if twin_of[tid].is_none() && hits * 2 >= gfaces.len() {
                        twin_of[cid] = Some(tid);
                        twin_of[tid] = Some(cid);
                    }
                }
            }
        }

        // 3. Collect shared edges between active adjacent chart pairs.
        let mut shared_by_pair: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
        for (eid, edge) in mesh.edges.iter().enumerate() {
            if edge.is_locked_interior
                || edge.is_boundary
                || edge.is_non_manifold
                || edge.is_forced_seam
            {
                continue;
            }
            let Some((f0, f1)) = edge.face_pair else {
                continue;
            };
            let c0 = face_to_chart[f0];
            let c1 = face_to_chart[f1];
            if c0 == c1 || c0 == usize::MAX || c1 == usize::MAX || !active[c0] || !active[c1] {
                continue;
            }
            let key = if c0 < c1 { (c0, c1) } else { (c1, c0) };
            shared_by_pair.entry(key).or_default().push(eid);
        }

        if shared_by_pair.is_empty() {
            break;
        }

        // 4. Filter coaxial tube candidates.
        let mut candidates: Vec<(f64, (usize, usize), Option<(usize, usize)>)> = Vec::new();
        for (pair, shared_edges) in shared_by_pair {
            if rejected_pairs.contains(&pair) {
                continue;
            }
            let (a, b) = pair;
            if ring_count[a] == 0 || ring_count[b] == 0 || ring_count[a] > 2 || ring_count[b] > 2 {
                continue;
            }
            if !allow_closed_tip_merge && (ring_count[a] != 2 || ring_count[b] != 2) {
                continue;
            }

            let twin_pair = if sym.active {
                match (twin_of[a], twin_of[b]) {
                    (Some(ta), Some(tb)) if ta != tb => {
                        let tkey = if ta < tb { (ta, tb) } else { (tb, ta) };
                        if tkey != pair {
                            Some(tkey)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(tkey) = twin_pair {
                if pair > tkey || rejected_pairs.contains(&tkey) {
                    continue;
                }
            }

            let merge_delta = if twin_pair.is_some() { 2 } else { 1 };
            if config.target_islands >= 1
                && active_chart_count.saturating_sub(merge_delta) < config.target_islands
            {
                continue;
            }

            if !verify_simple_closed_cycle(mesh, &shared_edges) {
                continue;
            }

            if let Some(crease_deg) = max_ring_crease_deg {
                let mut max_dih = 0.0f64;
                let mut len_sum = 0.0f64;
                let mut w_dih = 0.0f64;
                for &eid in &shared_edges {
                    let e = &mesh.edges[eid];
                    let ad = e.signed_dihedral_deg.abs();
                    max_dih = max_dih.max(ad);
                    let el = e.length.max(1e-8);
                    len_sum += el;
                    w_dih += el * ad;
                }
                let avg_dih = w_dih / len_sum.max(1e-12);
                if max_dih >= crease_deg || avg_dih >= crease_deg * 0.80 {
                    continue;
                }
            }

            let mut ring_verts: HashSet<usize> = HashSet::default();
            let mut ring_c = [0.0f64; 3];
            for &eid in &shared_edges {
                let e = &mesh.edges[eid];
                if ring_verts.insert(e.vertex_a) {
                    ring_c = add3(ring_c, mesh.positions[e.vertex_a]);
                }
                if ring_verts.insert(e.vertex_b) {
                    ring_c = add3(ring_c, mesh.positions[e.vertex_b]);
                }
            }
            ring_c = scale3(ring_c, 1.0 / ring_verts.len().max(1) as f64);
            let ring_r = ring_verts
                .iter()
                .map(|&v| norm_sq3(sub3(mesh.positions[v], ring_c)).sqrt())
                .sum::<f64>()
                / ring_verts.len().max(1) as f64;
            if ring_r <= 1e-8 {
                continue;
            }

            // Reject flaring closed tips (hands, feet, head) while keeping tapered tail tips.
            if ring_count[a] == 1
                && closed_tip_flares_beyond_ring(
                    mesh,
                    &charts[a].disk.global_faces,
                    &ring_verts,
                    ring_r,
                )
            {
                continue;
            }
            if ring_count[b] == 1
                && closed_tip_flares_beyond_ring(
                    mesh,
                    &charts[b].disk.global_faces,
                    &ring_verts,
                    ring_r,
                )
            {
                continue;
            }

            if ring_count[a] == 2 && ring_count[b] == 2 {
                if let (Some(ta), Some(tb)) = (
                    analyze_tubular_axis(mesh, &charts[a].disk.global_faces),
                    analyze_tubular_axis(mesh, &charts[b].disk.global_faces),
                ) {
                    let min_axis_dot = if max_ring_crease_deg.is_some() { 0.72 } else { 0.45 };
                    if dot3(ta.axis, tb.axis).abs() < min_axis_dot {
                        continue;
                    }
                }
            }

            candidates.push((ring_r, pair, twin_pair));
        }

        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|x, y| {
            x.0.partial_cmp(&y.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
        });

        let mut merged_any = false;
        for &(_, pair, twin_pair_opt) in &candidates {
            let (keep, drop) = if charts[pair.0].area_3d >= charts[pair.1].area_3d {
                (pair.0, pair.1)
            } else {
                (pair.1, pair.0)
            };
            if !active[keep] || !active[drop] {
                continue;
            }

            let mut merged_faces = Vec::with_capacity(
                charts[keep].disk.global_faces.len() + charts[drop].disk.global_faces.len(),
            );
            merged_faces.extend_from_slice(&charts[keep].disk.global_faces);
            merged_faces.extend_from_slice(&charts[drop].disk.global_faces);

            let (disks, seed_cuts) = open_organic_region_to_disks(
                mesh,
                &merged_faces,
                quad_graph,
                sym,
                &sym_vis,
                &sym_costs,
                0,
            );
            if disks.len() != 1 {
                rejected_pairs.insert(pair);
                continue;
            }
            let mut param = parameterize_single_disk_with_iters(&disks[0], trial_iters);
            if param.has_defects {
                let guarded = parameterize_single_disk_guarded_with_iters(&disks[0], trial_iters);
                if !guarded.has_defects {
                    param = guarded;
                }
            }
            if param.has_defects
                || param.sym_dirichlet_mean > sd_mean_cap
                || param.sym_dirichlet_p95 > sd_p95_cap
            {
                rejected_pairs.insert(pair);
                continue;
            }

            // If a bilateral twin pair exists, mirror & verify trial parameterization atomically.
            let mut twin_commit = None;
            if let Some(tpair) = twin_pair_opt {
                let (t_keep, t_drop) = if charts[tpair.0].area_3d >= charts[tpair.1].area_3d {
                    (tpair.0, tpair.1)
                } else {
                    (tpair.1, tpair.0)
                };
                if !active[t_keep] || !active[t_drop] {
                    continue;
                }
                let mut t_merged_faces = Vec::with_capacity(
                    charts[t_keep].disk.global_faces.len()
                        + charts[t_drop].disk.global_faces.len(),
                );
                t_merged_faces.extend_from_slice(&charts[t_keep].disk.global_faces);
                t_merged_faces.extend_from_slice(&charts[t_drop].disk.global_faces);

                let t_disks = if !seed_cuts.is_empty()
                    && seed_cuts.iter().all(|&eid| sym.mirror_edge[eid].is_some())
                {
                    let t_seed_set: HashSet<usize> = seed_cuts
                        .iter()
                        .filter_map(|&eid| sym.mirror_edge[eid])
                        .collect();
                    cut_group_to_disks_with_seed_cuts(
                        mesh,
                        &t_merged_faces,
                        &sym_costs,
                        &t_seed_set,
                        0,
                    )
                } else {
                    open_organic_region_to_disks(
                        mesh,
                        &t_merged_faces,
                        quad_graph,
                        sym,
                        &sym_vis,
                        &sym_costs,
                        0,
                    )
                    .0
                };
                if t_disks.len() != 1 {
                    rejected_pairs.insert(pair);
                    continue;
                }
                let mut t_param = parameterize_single_disk_with_iters(&t_disks[0], trial_iters);
                if t_param.has_defects {
                    let guarded =
                        parameterize_single_disk_guarded_with_iters(&t_disks[0], trial_iters);
                    if !guarded.has_defects {
                        t_param = guarded;
                    }
                }
                if t_param.has_defects
                    || t_param.sym_dirichlet_mean > sd_mean_cap
                    || t_param.sym_dirichlet_p95 > sd_p95_cap
                {
                    rejected_pairs.insert(pair);
                    continue;
                }
                twin_commit = Some((t_keep, t_drop, t_param));
            }

            // Commit merge(s).
            for &fid in &charts[drop].disk.global_faces {
                face_to_chart[fid] = keep;
            }
            charts[keep] = param;
            modified[keep] = true;
            active[drop] = false;
            active_chart_count -= 1;
            total_merged += 1;

            if let Some((t_keep, t_drop, t_param)) = twin_commit {
                for &fid in &charts[t_drop].disk.global_faces {
                    face_to_chart[fid] = t_keep;
                }
                charts[t_keep] = t_param;
                modified[t_keep] = true;
                active[t_drop] = false;
                active_chart_count -= 1;
                total_merged += 1;
                rejected_pairs.retain(|&(x, y)| {
                    x != t_keep && y != t_keep && x != t_drop && y != t_drop
                });
            }
            rejected_pairs.retain(|&(x, y)| x != keep && y != keep && x != drop && y != drop);
            merged_any = true;
            break;
        }

        if !merged_any {
            break;
        }
    }

    if total_merged > 0 {
        for cid in 0..charts.len() {
            if !active[cid] || !modified[cid] {
                continue;
            }
            let mut polished =
                parameterize_single_disk_with_iters(&charts[cid].disk, config.slim_iters);
            if polished.has_defects {
                let guarded = parameterize_single_disk_guarded_with_iters(
                    &charts[cid].disk,
                    config.slim_iters,
                );
                if !guarded.has_defects {
                    polished = guarded;
                }
            }
            if !polished.has_defects && polished.sym_dirichlet_mean.is_finite() {
                charts[cid] = polished;
            }
        }
        let mut compacted = Vec::with_capacity(charts.len() - total_merged);
        for (idx, chart) in charts.drain(..).enumerate() {
            if active[idx] {
                compacted.push(chart);
            }
        }
        *charts = compacted;
    }

    total_merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{unwrap_and_pack, MeshInput};

    fn make_tapered_quad_tube(rings: usize, segs: usize, close_tip: bool) -> MeshInput {
        let mut positions = Vec::new();
        for r in 0..=rings {
            let t = r as f64 / rings as f64;
            let rad = if close_tip {
                0.30 * (1.0 - 0.72 * t)
            } else {
                0.28 + 0.03 * (t * std::f64::consts::PI).sin()
            };
            let z = t * 2.4 - 1.2;
            for s in 0..segs {
                let ang = 2.0 * std::f64::consts::PI * (s as f64) / (segs as f64);
                positions.push([rad * ang.cos(), rad * ang.sin(), z]);
            }
        }
        let mut faces = Vec::new();
        let mut face_groups = Vec::new();
        let mut gid = 0u32;
        for r in 0..rings {
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                let a = r * segs + s;
                let b = r * segs + s1;
                let c = (r + 1) * segs + s1;
                let d = (r + 1) * segs + s;
                faces.push([a, b, c]);
                face_groups.push(gid);
                faces.push([a, c, d]);
                face_groups.push(gid);
                gid += 1;
            }
        }
        if close_tip {
            let cap_center = positions.len();
            positions.push([0.0, 0.0, 1.26]);
            let base = rings * segs;
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                faces.push([base + s, base + s1, cap_center]);
                face_groups.push(gid);
                gid += 1;
            }
        }
        MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups,
        }
    }

    #[test]
    fn tapered_tube_stays_single_organic_island_and_coaxial_merges() {
        let input = make_tapered_quad_tube(14, 10, true);
        let cfg = UnwrapConfig {
            organic_mode: true,
            symmetry_x: true,
            seam_bias: 1,
            ..UnwrapConfig::default()
        };
        let (out, stats) = unwrap_and_pack(&input, &cfg).expect("organic unwrap succeeds");
        assert_eq!(stats.chart_count, 1, "tapered tube should not salami-slice");
        assert!(out.uvs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()));

        // Explicitly split cylinder at mid-ring and verify `merge_coaxial_tube_charts` reunites it.
        let cyl = make_tapered_quad_tube(12, 10, false);
        let prepared = PreparedMesh::from_input(&cyl);
        let quad_graph = QuadLoopGraph::build(&prepared);
        let sym = XSymmetryMap::build(&prepared, false);
        let edge_vis = vec![0.5; prepared.edges.len()];
        let cut_costs: Vec<f64> = prepared.edges.iter().map(|e| e.length.max(1e-4)).collect();

        let half_cut_gids = 6 * 10;
        let mut faces_a = Vec::new();
        let mut faces_b = Vec::new();
        for (fid, &gid) in prepared.face_groups.iter().enumerate() {
            if (gid as usize) < half_cut_gids {
                faces_a.push(fid);
            } else {
                faces_b.push(fid);
            }
        }
        let disks_a = open_organic_region_to_disks(
            &prepared,
            &faces_a,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            0,
        )
        .0;
        let disks_b = open_organic_region_to_disks(
            &prepared,
            &faces_b,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            0,
        )
        .0;
        assert_eq!(disks_a.len(), 1);
        assert_eq!(disks_b.len(), 1);

        let mut charts = vec![
            parameterize_single_disk_with_iters(&disks_a[0], 10),
            parameterize_single_disk_with_iters(&disks_b[0], 10),
        ];
        let merged = merge_coaxial_tube_charts(
            &prepared,
            &mut charts,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            &cfg,
            None,
            true,
        );
        assert_eq!(merged, 1);
        assert_eq!(charts.len(), 1);
        assert!(!charts[0].has_defects);
    }

    #[test]
    fn hard_surface_coaxial_respects_sharp_creases_and_caps() {
        // Build a closed cap + 2 cylinder sleeves: sharp 90° rim separates cap from sleeve.
        let segs = 12usize;
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut face_groups = Vec::new();
        let mut gid = 0u32;

        // Ring 0..4 along Z
        for r in 0..=4 {
            let z = r as f64 * 0.4;
            for s in 0..segs {
                let ang = 2.0 * std::f64::consts::PI * (s as f64) / (segs as f64);
                positions.push([0.5 * ang.cos(), 0.5 * ang.sin(), z]);
            }
        }
        for r in 0..4 {
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                let a = r * segs + s;
                let b = r * segs + s1;
                let c = (r + 1) * segs + s1;
                let d = (r + 1) * segs + s;
                faces.push([a, b, c]);
                face_groups.push(gid);
                faces.push([a, c, d]);
                face_groups.push(gid);
                gid += 1;
            }
        }
        // Closed top cap at r=4 (90° sharp crease with sleeve wall).
        let cap_center = positions.len();
        positions.push([0.0, 0.0, 1.6]);
        let top_base = 4 * segs;
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            faces.push([top_base + s, top_base + s1, cap_center]);
            face_groups.push(gid);
            gid += 1;
        }

        let input = MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups,
        };
        let prepared = PreparedMesh::from_input(&input);
        let quad_graph = QuadLoopGraph::build(&prepared);
        let sym = XSymmetryMap::build(&prepared, false);
        let edge_vis = vec![0.5; prepared.edges.len()];
        let cut_costs: Vec<f64> = prepared.edges.iter().map(|e| e.length.max(1e-4)).collect();

        let mut sleeve_a = Vec::new();
        let mut sleeve_b = Vec::new();
        let mut cap = Vec::new();
        for (fid, &fg) in prepared.face_groups.iter().enumerate() {
            let u = fg as usize;
            if u < 2 * segs {
                sleeve_a.push(fid);
            } else if u < 4 * segs {
                sleeve_b.push(fid);
            } else {
                cap.push(fid);
            }
        }
        let d_a = open_organic_region_to_disks(
            &prepared,
            &sleeve_a,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            0,
        )
        .0;
        let d_b = open_organic_region_to_disks(
            &prepared,
            &sleeve_b,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            0,
        )
        .0;
        let d_c = crate::segment::cut_group_to_disks(&prepared, &cap, &cut_costs, 0);
        let mut charts = vec![
            parameterize_single_disk_with_iters(&d_a[0], 10),
            parameterize_single_disk_with_iters(&d_b[0], 10),
            parameterize_single_disk_with_iters(&d_c[0], 10),
        ];
        let cfg = UnwrapConfig::default();
        let merged = merge_coaxial_tube_charts(
            &prepared,
            &mut charts,
            &quad_graph,
            &sym,
            &edge_vis,
            &cut_costs,
            &cfg,
            Some(cfg.hard_crease_deg),
            false,
        );
        // Should merge the two coaxial sleeve halves into 1, while NEVER merging the sharp 90° cap.
        assert_eq!(merged, 1);
        assert_eq!(charts.len(), 2);
    }
}
