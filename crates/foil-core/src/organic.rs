use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bvh::TriangleBvh;
use crate::fast_hash::{HashMap, HashSet};
use crate::mesh::{add3, cross3, norm_sq3, normalize3, scale3, sub3, PreparedMesh};
use crate::parameterize::ParameterizedChart;
use crate::quad_loops::{
    find_quad_loop_cut_path, select_organic_meridian_cuts, verify_simple_closed_cycle, HeapItem,
    QuadLoopGraph, XSymmetryMap,
};
use crate::segment::{cut_group_to_disks_with_seed_cuts, symmetric_eigen_3x3, ChartDisk};
use crate::UnwrapConfig;

/// Fast 7-ray inward cone Shape Diameter Function per vertex, smoothed over quad topology
/// and mirror-averaged across X=0 when symmetry is active.
fn compute_vertex_sdf(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
) -> Vec<f64> {
    let vert_count = mesh.positions.len();
    let mut vert_normals = vec![[0.0f64; 3]; vert_count];
    for (fid, &tri) in mesh.faces.iter().enumerate() {
        let weighted = scale3(mesh.face_normals[fid], mesh.face_areas[fid]);
        for &v in &tri {
            vert_normals[v] = add3(vert_normals[v], weighted);
        }
    }
    for vn in &mut vert_normals {
        *vn = normalize3(*vn).0;
    }

    let bvh = TriangleBvh::build(&mesh.positions, &mesh.faces);
    let sin_cone = 30.0f64.to_radians().sin();
    let cos_cone = 30.0f64.to_radians().cos();

    let eval_vert = |v: usize| -> f64 {
        let p = mesh.positions[v];
        let n = vert_normals[v];
        let inward = scale3(n, -1.0);
        let ref_vec = if inward[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let (t1, _) = normalize3(cross3(inward, ref_vec));
        let t2 = cross3(inward, t1);

        let origin = [
            (p[0] + 2e-4 * inward[0]) as f32,
            (p[1] + 2e-4 * inward[1]) as f32,
            (p[2] + 2e-4 * inward[2]) as f32,
        ];

        let mut hits = [0.0f64; 7];
        let mut hit_count = 0usize;

        let dir0 = [inward[0] as f32, inward[1] as f32, inward[2] as f32];
        if let Some(d) = bvh.closest_hit_distance(origin, dir0, 2e-4, 2.2) {
            hits[hit_count] = d as f64;
            hit_count += 1;
        }
        for k in 0..6 {
            let phi = (k as f64) * (std::f64::consts::PI / 3.0);
            let tang = add3(scale3(t1, phi.cos()), scale3(t2, phi.sin()));
            let dir = add3(scale3(inward, cos_cone), scale3(tang, sin_cone));
            let dir_f32 = [dir[0] as f32, dir[1] as f32, dir[2] as f32];
            if let Some(d) = bvh.closest_hit_distance(origin, dir_f32, 2e-4, 2.2) {
                hits[hit_count] = d as f64;
                hit_count += 1;
            }
        }

        if hit_count == 0 {
            0.05
        } else {
            let slice = &mut hits[..hit_count];
            slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            slice[hit_count / 3]
        }
    };

    #[cfg(feature = "parallel")]
    let mut sdf: Vec<f64> = (0..vert_count).into_par_iter().map(eval_vert).collect();
    #[cfg(not(feature = "parallel"))]
    let mut sdf: Vec<f64> = (0..vert_count).map(eval_vert).collect();

    for _pass in 0..3 {
        let prev = sdf.clone();
        for v in 0..vert_count {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for &eid in &quad_graph.vert_quad_edges[v] {
                let edge = &mesh.edges[eid];
                let nbr = if edge.vertex_a == v {
                    edge.vertex_b
                } else {
                    edge.vertex_a
                };
                sum += prev[nbr];
                cnt += 1;
            }
            if cnt > 0 {
                sdf[v] = 0.5 * prev[v] + 0.5 * (sum / cnt as f64);
            }
        }
    }

    sym.symmetrize_scalar_verts(&mut sdf);
    sdf
}

struct CandidateJointLoop {
    edges: Vec<usize>,
    mirror_edges: Option<Vec<usize>>,
    is_self_symmetric: bool,
    verts: HashSet<usize>,
    score: f64,
    adds_charts: usize,
}

/// Groups separating natural closed quad loops into parallel tube-ring stacks and computes
/// anatomical root (shoulder/hip/tail), distal bottleneck (wrist/ankle), and trunk-pinch
/// (neck) score bonuses plus interior-ring suppression sets keyed by sorted edge signature.
fn compute_tube_stack_bonuses(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    entries: &[(Vec<usize>, usize, f64, bool)], // (sorted_edges, small_poly_count, small_area, is_self_sym)
    total_mesh_area: f64,
    seam_bias: u8,
) -> (HashMap<Vec<usize>, f64>, HashSet<Vec<usize>>) {
    let mut bonuses: HashMap<Vec<usize>, f64> = HashMap::default();
    let mut suppressed: HashSet<Vec<usize>> = HashSet::default();
    let n = entries.len();
    if n < 2 {
        return (bonuses, suppressed);
    }

    let mut loop_perims = Vec::with_capacity(n);
    let mut poly_to_loops: HashMap<usize, Vec<usize>> = HashMap::default();
    for (idx, (edges, _, _, _)) in entries.iter().enumerate() {
        let mut p = 0.0f64;
        for &eid in edges {
            p += mesh.edges[eid].length;
            if let (Some(p0), Some(p1)) = quad_graph.edge_polys[eid] {
                poly_to_loops.entry(p0).or_default().push(idx);
                poly_to_loops.entry(p1).or_default().push(idx);
            }
        }
        loop_perims.push(p);
    }

    let mut pair_shared: HashMap<(usize, usize), usize> = HashMap::default();
    for list in poly_to_loops.values() {
        if list.len() < 2 || list.len() > 16 {
            continue;
        }
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                let a = list[i];
                let b = list[j];
                if a == b {
                    continue;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                *pair_shared.entry(key).or_default() += 1;
            }
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for ((a, b), shared_polys) in pair_shared {
        let len_a = entries[a].0.len();
        let len_b = entries[b].0.len();
        if len_a.abs_diff(len_b) > 2 {
            continue;
        }
        let min_len = len_a.min(len_b);
        let poly_diff = entries[a].1.abs_diff(entries[b].1);
        if shared_polys * 5 >= min_len * 3 && poly_diff <= len_a.max(len_b) * 2 + 4 {
            adj[a].push(b);
            adj[b].push(a);
        }
    }

    let mut visited = vec![false; n];
    for seed in 0..n {
        if visited[seed] || adj[seed].is_empty() {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        visited[seed] = true;
        q.push_back(seed);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        if comp.len() < 2 {
            continue;
        }

        // Order stack from smallest distal piece to largest proximal root piece.
        comp.sort_by_key(|&idx| entries[idx].1);
        for &idx in &comp {
            suppressed.insert(entries[idx].0.clone());
        }

        let k = comp.len();
        let is_self_sym = entries[comp[k - 1]].3;
        let max_area = entries[comp[k - 1]].2;
        let min_area = entries[comp[0]].2;

        if is_self_sym {
            let is_tapered_tail = min_area < 0.04 * total_mesh_area
                && loop_perims[comp[0]] <= 0.78 * loop_perims[comp[k - 1]]
                && max_area <= 0.35 * total_mesh_area;
            if is_tapered_tail {
                // Midline tapered tail: cut ONLY at the proximal root so the entire tail stays 1 island.
                let root_idx = comp[k - 1];
                let sig = &entries[root_idx].0;
                suppressed.remove(sig);
                bonuses
                    .entry(sig.clone())
                    .and_modify(|v| *v = v.max(2.2))
                    .or_insert(2.2);
            } else if max_area <= 0.26 * total_mesh_area && k >= 3 {
                // Self-symmetric neck/pinch stack: designate ONLY tightest bottleneck (never torso waist).
                let min_idx = *comp
                    .iter()
                    .min_by(|&&a, &&b| {
                        loop_perims[a]
                            .partial_cmp(&loop_perims[b])
                            .unwrap_or(Ordering::Equal)
                    })
                    .unwrap();
                let sig = &entries[min_idx].0;
                suppressed.remove(sig);
                bonuses
                    .entry(sig.clone())
                    .and_modify(|v| *v = v.max(2.0))
                    .or_insert(2.0);
            }
        } else {
            let mut root_pos = None;
            if max_area <= 0.35 * total_mesh_area {
                let root_idx = comp[k - 1];
                let sig = &entries[root_idx].0;
                suppressed.remove(sig);
                bonuses
                    .entry(sig.clone())
                    .and_modify(|v| *v = v.max(2.2))
                    .or_insert(2.2);
                root_pos = Some(k - 1);
            }
            // Distal bottleneck (Wrist / Ankle) only when a flared distal appendage exists.
            if min_area >= 0.012 * total_mesh_area {
                let distal_span = (k / 3).max(1).min(k);
                let (dist_pos, &dist_idx) = comp[..distal_span]
                    .iter()
                    .enumerate()
                    .min_by(|&(_, &a), &(_, &b)| {
                        loop_perims[a]
                            .partial_cmp(&loop_perims[b])
                            .unwrap_or(Ordering::Equal)
                    })
                    .unwrap();
                let far_from_root = root_pos.is_none_or(|rp| rp.abs_diff(dist_pos) >= 4);
                let has_flare = loop_perims[comp[0]] >= 0.85 * loop_perims[dist_idx]
                    || min_area >= 0.02 * total_mesh_area;
                if far_from_root && has_flare {
                    let sig = &entries[dist_idx].0;
                    suppressed.remove(sig);
                    bonuses
                        .entry(sig.clone())
                        .and_modify(|v| *v = v.max(1.85))
                        .or_insert(1.85);
                }
            }
            // Mid-limb joint (Knee / Elbow) only when `LESS_STRETCH` (seam_bias == 0) on long legs.
            if seam_bias == 0 && k >= 14 && max_area >= 0.08 * total_mesh_area {
                let lo = (k / 3).max(3);
                let hi = (k * 2 / 3).min(k.saturating_sub(4));
                if lo < hi {
                    let mid_idx = *comp[lo..=hi]
                        .iter()
                        .min_by(|&&a, &&b| {
                            loop_perims[a]
                                .partial_cmp(&loop_perims[b])
                                .unwrap_or(Ordering::Equal)
                        })
                        .unwrap();
                    let sig = &entries[mid_idx].0;
                    suppressed.remove(sig);
                    bonuses
                        .entry(sig.clone())
                        .and_modify(|v| *v = v.max(0.85))
                        .or_insert(0.85);
                }
            }
        }
    }

    (bonuses, suppressed)
}

fn loop_edge_vertices(mesh: &PreparedMesh, edges: &[usize]) -> Vec<usize> {
    let mut verts = Vec::with_capacity(edges.len());
    let mut seen: HashSet<usize> = HashSet::with_capacity_and_hasher(edges.len(), Default::default());
    for &eid in edges {
        let edge = &mesh.edges[eid];
        if seen.insert(edge.vertex_a) {
            verts.push(edge.vertex_a);
        }
        if seen.insert(edge.vertex_b) {
            verts.push(edge.vertex_b);
        }
    }
    verts
}

/// Lockstep dual-BFS across polygons to verify whether `loop_edges` partitions a connected region
/// into two separate pieces, returning `(small_side_polys, touches_forced_or_bnd)` in O(|small|).
fn check_separating_loop(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    poly_adj: &[Vec<(usize, usize)>],
    region_poly_total: usize,
    loop_edge_set: &HashSet<usize>,
    blocked_edges: &HashSet<usize>,
    seed_edge: usize,
) -> Option<(Vec<usize>, bool)> {
    let (Some(p0), Some(p1)) = quad_graph.edge_polys[seed_edge] else {
        return None;
    };
    if p0 == p1 {
        return None;
    }

    let mut side_of: HashMap<usize, u8> = HashMap::default();
    side_of.insert(p0, 0);
    side_of.insert(p1, 1);

    let mut q0 = VecDeque::new();
    let mut q1 = VecDeque::new();
    q0.push_back(p0);
    q1.push_back(p1);
    let mut list0 = vec![p0];
    let mut list1 = vec![p1];

    let step_queue = |q: &mut VecDeque<usize>,
                      own_list: &mut Vec<usize>,
                      own_side: u8,
                      other_side: u8,
                      side_of: &mut HashMap<usize, u8>|
     -> Result<bool, ()> {
        let Some(cur_p) = q.pop_front() else {
            return Ok(false);
        };
        for &(nbr_p, eid) in &poly_adj[cur_p] {
            if loop_edge_set.contains(&eid) || blocked_edges.contains(&eid) {
                continue;
            }
            if let Some(&s) = side_of.get(&nbr_p) {
                if s == other_side {
                    return Err(());
                }
            } else {
                side_of.insert(nbr_p, own_side);
                own_list.push(nbr_p);
                q.push_back(nbr_p);
            }
        }
        Ok(true)
    };

    let small_side = loop {
        match step_queue(&mut q0, &mut list0, 0, 1, &mut side_of) {
            Err(()) => return None,
            Ok(false) => break list0,
            Ok(true) => {}
        }
        match step_queue(&mut q1, &mut list1, 1, 0, &mut side_of) {
            Err(()) => return None,
            Ok(false) => break list1,
            Ok(true) => {}
        }
    };

    let _ = mesh;
    let remaining = region_poly_total.saturating_sub(small_side.len());
    if small_side.is_empty() || remaining == 0 {
        return None;
    }
    Some((small_side, true))
}

/// Extracts simple closed separating boundary cycles from a slice of edge IDs.
fn extract_simple_closed_cycles(mesh: &PreparedMesh, bnd_edges: &[usize]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
    for &eid in bnd_edges {
        let e = &mesh.edges[eid];
        adj.entry(e.vertex_a).or_default().push((e.vertex_b, eid));
        adj.entry(e.vertex_b).or_default().push((e.vertex_a, eid));
    }

    let mut visited_v: HashSet<usize> = HashSet::default();
    let mut keys: Vec<usize> = adj.keys().copied().collect();
    keys.sort_unstable();
    let mut cycles = Vec::new();

    for seed in keys {
        if visited_v.contains(&seed) {
            continue;
        }
        let mut comp_v = Vec::new();
        let mut q = VecDeque::new();
        visited_v.insert(seed);
        q.push_back(seed);
        let mut is_simple = true;
        while let Some(u) = q.pop_front() {
            comp_v.push(u);
            let deg = adj.get(&u).map_or(0, |a| a.len());
            if deg != 2 {
                is_simple = false;
            }
            if let Some(nbrs) = adj.get(&u) {
                for &(w, _) in nbrs {
                    if visited_v.insert(w) {
                        q.push_back(w);
                    }
                }
            }
        }
        if !is_simple || comp_v.len() < 4 {
            continue;
        }

        let mut ring_verts = Vec::with_capacity(comp_v.len());
        let mut ring_edges = Vec::with_capacity(comp_v.len());
        let mut prev_v = usize::MAX;
        let mut cur_v = seed;
        let mut ok = true;
        for _step in 0..comp_v.len() {
            ring_verts.push(cur_v);
            let nbrs = &adj[&cur_v];
            let next_pair = if nbrs[0].0 != prev_v {
                nbrs[0]
            } else if nbrs[1].0 != prev_v {
                nbrs[1]
            } else {
                ok = false;
                break;
            };
            ring_edges.push(next_pair.1);
            prev_v = cur_v;
            cur_v = next_pair.0;
        }
        if ok && cur_v == seed && ring_edges.len() >= 4 {
            cycles.push((ring_verts, ring_edges));
        }
    }

    cycles
}

fn ordered_path_verts(mesh: &PreparedMesh, start_v: usize, path_edges: &[usize]) -> Option<Vec<usize>> {
    let mut verts = Vec::with_capacity(path_edges.len() + 1);
    let mut cur = start_v;
    verts.push(cur);
    for &eid in path_edges {
        let e = &mesh.edges[eid];
        if e.vertex_a == cur {
            cur = e.vertex_b;
        } else if e.vertex_b == cur {
            cur = e.vertex_a;
        } else {
            return None;
        }
        verts.push(cur);
    }
    Some(verts)
}

/// Snaps a rough separating polygon ring onto clean quad loops inside a ±3-hop local vertex band,
/// preserving exact X-symmetry when `sym.active`.
fn snap_ring_to_quad_loop(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    raw_ring_verts: &[usize],
    raw_ring_edges: &[usize],
    edge_vis: &[f64],
    cut_costs: &[f64],
    x_center: f64,
) -> Option<Vec<usize>> {
    let m = raw_ring_verts.len();
    if m < 4 || raw_ring_edges.len() != m {
        return None;
    }

    // Build ±3-hop band around `raw_ring_verts`, recording hop distance and nearest ring index.
    let mut hop_from_ring: HashMap<usize, usize> = HashMap::default();
    let mut nearest_idx: HashMap<usize, usize> = HashMap::default();
    let mut q = VecDeque::new();
    for (idx, &v) in raw_ring_verts.iter().enumerate() {
        hop_from_ring.insert(v, 0);
        nearest_idx.insert(v, idx);
        q.push_back((v, 0usize, idx));
    }
    while let Some((v, hop, idx)) = q.pop_front() {
        if hop >= 3 {
            continue;
        }
        for &eid in &quad_graph.vert_quad_edges[v] {
            let edge = &mesh.edges[eid];
            if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
                continue;
            }
            let w = if edge.vertex_a == v {
                edge.vertex_b
            } else {
                edge.vertex_a
            };
            if !hop_from_ring.contains_key(&w) {
                hop_from_ring.insert(w, hop + 1);
                nearest_idx.insert(w, idx);
                q.push_back((w, hop + 1, idx));
            }
        }
    }

    let mut band_edges: Vec<usize> = Vec::new();
    let mut band_costs = cut_costs.to_vec();
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
            continue;
        }
        let (Some(&ha), Some(&hb)) = (
            hop_from_ring.get(&edge.vertex_a),
            hop_from_ring.get(&edge.vertex_b),
        ) else {
            continue;
        };
        if sym.active && sym.mirror_edge[eid].is_none() {
            continue;
        }
        let hop_avg = 0.5 * (ha + hb) as f64;
        band_costs[eid] = cut_costs[eid].max(1e-8) * (1.0 + 0.55 * hop_avg);
        band_edges.push(eid);
    }
    if band_edges.len() < 4 {
        return None;
    }

    let mut min_rx = f64::INFINITY;
    let mut max_rx = f64::NEG_INFINITY;
    for &v in raw_ring_verts {
        let rx = mesh.positions[v][0] - x_center;
        min_rx = min_rx.min(rx);
        max_rx = max_rx.max(rx);
    }

    // Case A: Midline / Self-Symmetric Branch (e.g., Head/Neck, Tail) -> trace +X half-arc and mirror.
    if sym.active && min_rx < -0.015 && max_rx > 0.015 {
        let mut ring_mid_cands: Vec<(usize, usize)> = Vec::new();
        for (idx, &rv) in raw_ring_verts.iter().enumerate() {
            if sym.mirror_vert[rv] == Some(rv) {
                ring_mid_cands.push((idx, rv));
                continue;
            }
            // Check within 2 hops for an exact midline vertex near `rv`.
            let mut best_u = None;
            let mut local_seen: HashSet<usize> = HashSet::default();
            let mut lq = VecDeque::new();
            local_seen.insert(rv);
            lq.push_back((rv, 0usize));
            while let Some((u, h)) = lq.pop_front() {
                if sym.mirror_vert[u] == Some(u) {
                    best_u = Some(u);
                    break;
                }
                if h >= 2 {
                    continue;
                }
                for &eid in &quad_graph.vert_quad_edges[u] {
                    let e = &mesh.edges[eid];
                    let w = if e.vertex_a == u { e.vertex_b } else { e.vertex_a };
                    if hop_from_ring.contains_key(&w) && local_seen.insert(w) {
                        lq.push_back((w, h + 1));
                    }
                }
            }
            if let Some(u) = best_u {
                ring_mid_cands.push((idx, u));
            }
        }

        if ring_mid_cands.len() >= 2 {
            ring_mid_cands.sort_by_key(|&(idx, u)| {
                let d = (mesh.positions[u][0] - x_center).abs();
                ((d * 1e9) as u64, idx, u)
            });
            let (ia, va) = ring_mid_cands[0];
            if let Some(&(_, vb)) = ring_mid_cands.iter().find(|&&(ib, vb)| {
                vb != va && ia.abs_diff(ib).min(m - ia.abs_diff(ib)) >= (m / 4).max(1)
            }) {
                let pos_edges: HashSet<usize> = band_edges
                    .iter()
                    .copied()
                    .filter(|&eid| {
                        let e = &mesh.edges[eid];
                        if sym.is_midline_edge[eid] || (e.midpoint[0] - x_center) < -1e-4 {
                            return false;
                        }
                        let a_mid = sym.mirror_vert[e.vertex_a] == Some(e.vertex_a);
                        let b_mid = sym.mirror_vert[e.vertex_b] == Some(e.vertex_b);
                        if a_mid && e.vertex_a != va && e.vertex_a != vb {
                            return false;
                        }
                        if b_mid && e.vertex_b != va && e.vertex_b != vb {
                            return false;
                        }
                        true
                    })
                    .collect();

                let src: HashSet<usize> = [va].into_iter().collect();
                let tgt: HashSet<usize> = [vb].into_iter().collect();
                if let Some(pos_path) = find_quad_loop_cut_path(
                    mesh,
                    quad_graph,
                    &pos_edges,
                    edge_vis,
                    &band_costs,
                    &src,
                    &tgt,
                    None,
                ) {
                    if let Some(neg_path) = sym.mirror_edge_set(&pos_path) {
                        let mut full = Vec::with_capacity(pos_path.len() + neg_path.len());
                        full.extend_from_slice(&pos_path);
                        full.extend(neg_path.into_iter().rev());
                        if verify_simple_closed_cycle(mesh, &full) {
                            return Some(full);
                        }
                    }
                }
            }
        }
    }

    // Case B: Off-midline `+X` branch (or asymmetric mesh) -> 2-pass antipodal quad-loop snap.
    let allowed_edges: Vec<usize> = if sym.active && min_rx > -0.015 {
        band_edges
            .iter()
            .copied()
            .filter(|&eid| (mesh.edges[eid].midpoint[0] - x_center) > 0.002)
            .collect()
    } else {
        band_edges
    };

    let mut vert_allowed_deg: HashMap<usize, usize> = HashMap::default();
    for &eid in &allowed_edges {
        let e = &mesh.edges[eid];
        *vert_allowed_deg.entry(e.vertex_a).or_default() += 1;
        *vert_allowed_deg.entry(e.vertex_b).or_default() += 1;
    }

    let route_antipodal = |raw_ring: &[usize], raw_split_b: usize| -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        let rm = raw_ring.len();
        if rm < 4 || raw_split_b == 0 || raw_split_b >= rm {
            return None;
        }
        // Rotate ring so `ring[0]` has `vert_allowed_deg >= 2` when available, and pick a healthy
        // antipodal anchor closest to `rm / 2` so isolated unmatched symmetry edges never block routing.
        let rot_start = (0..rm)
            .find(|&i| vert_allowed_deg.get(&raw_ring[i]).copied().unwrap_or(0) >= 2)
            .unwrap_or(0);
        let mut ring = Vec::with_capacity(rm);
        ring.extend_from_slice(&raw_ring[rot_start..]);
        ring.extend_from_slice(&raw_ring[..rot_start]);
        let target_b = rm / 2;
        let split_b = (1..rm)
            .filter(|&i| vert_allowed_deg.get(&ring[i]).copied().unwrap_or(0) >= 2)
            .min_by_key(|&i| i.abs_diff(target_b))
            .unwrap_or(raw_split_b);

        let mut r_hop: HashMap<usize, usize> = HashMap::default();
        let mut r_idx: HashMap<usize, usize> = HashMap::default();
        let mut rq = VecDeque::new();
        for (idx, &v) in ring.iter().enumerate() {
            r_hop.insert(v, 0);
            r_idx.insert(v, idx);
            rq.push_back((v, 0usize, idx));
        }
        while let Some((v, hop, idx)) = rq.pop_front() {
            if hop >= 3 {
                continue;
            }
            for &eid in &quad_graph.vert_quad_edges[v] {
                let edge = &mesh.edges[eid];
                if !hop_from_ring.contains_key(&edge.vertex_a)
                    || !hop_from_ring.contains_key(&edge.vertex_b)
                {
                    continue;
                }
                let w = if edge.vertex_a == v {
                    edge.vertex_b
                } else {
                    edge.vertex_a
                };
                if !r_hop.contains_key(&w) {
                    r_hop.insert(w, hop + 1);
                    r_idx.insert(w, idx);
                    rq.push_back((w, hop + 1, idx));
                }
            }
        }

        let va = ring[0];
        let vb = ring[split_b];
        let arc1_edges: HashSet<usize> = allowed_edges
            .iter()
            .copied()
            .filter(|&eid| {
                let e = &mesh.edges[eid];
                let (Some(&ia), Some(&ib)) = (r_idx.get(&e.vertex_a), r_idx.get(&e.vertex_b)) else {
                    return false;
                };
                ia <= split_b && ib <= split_b
            })
            .collect();

        let src1: HashSet<usize> = [va].into_iter().collect();
        let tgt1: HashSet<usize> = [vb].into_iter().collect();
        let p1 = find_quad_loop_cut_path(
            mesh,
            quad_graph,
            &arc1_edges,
            edge_vis,
            &band_costs,
            &src1,
            &tgt1,
            None,
        )?;
        let p1_verts = ordered_path_verts(mesh, va, &p1)?;
        let p1_interior: HashSet<usize> = p1_verts
            .iter()
            .copied()
            .skip(1)
            .take(p1_verts.len().saturating_sub(2))
            .collect();

        let arc2_edges: HashSet<usize> = allowed_edges
            .iter()
            .copied()
            .filter(|&eid| {
                let e = &mesh.edges[eid];
                if p1_interior.contains(&e.vertex_a) || p1_interior.contains(&e.vertex_b) {
                    return false;
                }
                let (Some(&ia), Some(&ib)) = (r_idx.get(&e.vertex_a), r_idx.get(&e.vertex_b)) else {
                    return false;
                };
                (ia == 0 || ia >= split_b) && (ib == 0 || ib >= split_b)
            })
            .collect();

        let p2 = find_quad_loop_cut_path(
            mesh,
            quad_graph,
            &arc2_edges,
            edge_vis,
            &band_costs,
            &tgt1,
            &src1,
            None,
        )?;
        let p2_verts = ordered_path_verts(mesh, vb, &p2)?;

        let mut combined_edges = Vec::with_capacity(p1.len() + p2.len());
        combined_edges.extend_from_slice(&p1);
        combined_edges.extend_from_slice(&p2);
        if !verify_simple_closed_cycle(mesh, &combined_edges) {
            return None;
        }

        let mut cycle_verts = Vec::with_capacity(combined_edges.len());
        cycle_verts.extend(p1_verts.iter().take(p1_verts.len().saturating_sub(1)));
        let half_split = cycle_verts.len();
        let p1_mid_idx = (p1_verts.len() / 2).clamp(1, half_split.saturating_sub(1).max(1));
        cycle_verts.extend(p2_verts.iter().take(p2_verts.len().saturating_sub(1)));
        let p2_mid_idx = half_split + (p2_verts.len() / 2).clamp(1, p2_verts.len().saturating_sub(2).max(1));

        // Rotate cycle vertices so pass 2 starts at p1_mid and splits at p2_mid.
        let mut rotated = Vec::with_capacity(cycle_verts.len());
        rotated.extend_from_slice(&cycle_verts[p1_mid_idx..]);
        rotated.extend_from_slice(&cycle_verts[..p1_mid_idx]);
        let rot_split = p2_mid_idx.saturating_sub(p1_mid_idx);
        Some((combined_edges, rotated, vec![rot_split]))
    };

    if let Some((pass1_edges, rotated_verts, split_info)) = route_antipodal(raw_ring_verts, m / 2) {
        let rot_split = split_info[0];
        if rot_split > 1 && rot_split + 1 < rotated_verts.len() {
            if let Some((pass2_edges, _, _)) = route_antipodal(&rotated_verts, rot_split) {
                return Some(pass2_edges);
            }
        }
        return Some(pass1_edges);
    }

    // Fallback: return raw separating boundary edges if they satisfy symmetry constraints.
    if (!sym.active || raw_ring_edges.iter().all(|&eid| sym.mirror_edge[eid].is_some()))
        && verify_simple_closed_cycle(mesh, raw_ring_edges)
    {
        return Some(raw_ring_edges.to_vec());
    }
    None
}

/// Discovers candidate anatomical branch-root and flared-distal loops (including across 5-pole
/// shoulders, hips, and necks) via centroid-anchored FPS and geodesic level-set perimeter sweeps.
fn discover_bridged_joint_loops(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    poly_adj: &[Vec<(usize, usize)>],
    total_mesh_area: f64,
    sdf: &[f64],
    edge_vis: &[f64],
    cut_costs: &[f64],
) -> Vec<(Vec<usize>, f64)> {
    let vert_count = mesh.positions.len();
    if vert_count < 24 || quad_graph.poly_count < 12 {
        return Vec::new();
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut centroid = [0.0f64; 3];
    for &p in &mesh.positions {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        centroid = add3(centroid, p);
    }
    centroid = scale3(centroid, 1.0 / vert_count as f64);
    let x_center = 0.5 * (min_x + max_x);

    // Centroid-anchored `core_seed` (preferring vertices near X=0 when symmetrical).
    let mut core_seed_opt = if sym.active {
        (0..vert_count)
            .filter(|&v| (mesh.positions[v][0] - x_center).abs() <= 0.08)
            .min_by(|&a, &b| {
                let da = norm_sq3(sub3(mesh.positions[a], centroid));
                let db = norm_sq3(sub3(mesh.positions[b], centroid));
                da.partial_cmp(&db).unwrap_or(Ordering::Equal)
            })
    } else {
        None
    };
    if core_seed_opt.is_none() {
        core_seed_opt = (0..vert_count).min_by(|&a, &b| {
            let da = norm_sq3(sub3(mesh.positions[a], centroid));
            let db = norm_sq3(sub3(mesh.positions[b], centroid));
            da.partial_cmp(&db).unwrap_or(Ordering::Equal)
        });
    }
    let core_seed = core_seed_opt.unwrap_or(0);

    let edge_dijkstra = |seeds: &[usize], limit: f64| -> Vec<f64> {
        let mut dist = vec![f64::INFINITY; vert_count];
        let mut heap = BinaryHeap::new();
        for &s in seeds {
            dist[s] = 0.0;
            heap.push(HeapItem { cost: 0.0, id: s });
        }
        while let Some(HeapItem { cost, id: u }) = heap.pop() {
            if cost > dist[u] || cost > limit {
                continue;
            }
            for &eid in &quad_graph.vert_quad_edges[u] {
                let edge = &mesh.edges[eid];
                let w = if edge.vertex_a == u {
                    edge.vertex_b
                } else {
                    edge.vertex_a
                };
                let cand = cost + edge.length.max(1e-8);
                if cand < dist[w] && cand <= limit {
                    dist[w] = cand;
                    heap.push(HeapItem { cost: cand, id: w });
                }
            }
        }
        dist
    };

    let dist_from_core = edge_dijkstra(&[core_seed], f64::INFINITY);
    let max_core_d = dist_from_core
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .fold(0.0f64, f64::max)
        .max(1e-6);

    let mut best_dists = dist_from_core.clone();
    let mut extremities: Vec<usize> = Vec::new();
    for _round in 0..10 {
        let mut far_v = None;
        let mut far_d = 0.20 * max_core_d;
        let min_core_req = 0.25 * max_core_d;
        for v in 0..vert_count {
            if best_dists[v].is_finite()
                && best_dists[v] > far_d
                && dist_from_core[v] > min_core_req
            {
                far_d = best_dists[v];
                far_v = Some(v);
            }
        }
        let Some(raw_ext) = far_v else {
            break;
        };
        let canon_ext = if sym.active {
            if let Some(mv) = sym.mirror_vert[raw_ext] {
                if mesh.positions[raw_ext][0] < mesh.positions[mv][0] - 1e-4 {
                    mv
                } else {
                    raw_ext
                }
            } else {
                raw_ext
            }
        } else {
            raw_ext
        };
        extremities.push(canon_ext);

        let mut seeds = vec![canon_ext];
        if sym.active {
            if let Some(mv) = sym.mirror_vert[canon_ext] {
                if mv != canon_ext {
                    seeds.push(mv);
                }
            }
        }
        let local_d = edge_dijkstra(&seeds, f64::INFINITY);
        for v in 0..vert_count {
            best_dists[v] = best_dists[v].min(local_d[v]);
        }
    }

    // Precompute vertex -> incident polygon indices once.
    let mut vert_polys: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for (p, tris) in quad_graph.poly_tris.iter().enumerate() {
        let mut seen_v = [usize::MAX; 8];
        let mut seen_n = 0usize;
        for &fid in tris {
            for &v in &mesh.faces[fid] {
                if !seen_v[..seen_n].contains(&v) {
                    if seen_n < seen_v.len() {
                        seen_v[seen_n] = v;
                        seen_n += 1;
                    }
                    vert_polys[v].push(p);
                }
            }
        }
    }

    let poly_count = quad_graph.poly_count;
    let mut out_loops: Vec<(Vec<usize>, f64)> = Vec::new();
    let mut tested_mir: HashSet<usize> = HashSet::default();

    for ext_v in extremities {
        if tested_mir.contains(&ext_v) || vert_polys[ext_v].is_empty() {
            continue;
        }
        tested_mir.insert(ext_v);
        if let Some(mv) = sym.mirror_vert[ext_v] {
            tested_mir.insert(mv);
        }

        let max_r = (dist_from_core[ext_v] * 1.08).max(0.20 * max_core_d);
        let d_tip = edge_dijkstra(&[ext_v], max_r);

        let mut poly_dist = vec![f64::INFINITY; poly_count];
        for (p, tris) in quad_graph.poly_tris.iter().enumerate() {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            let mut ok = !tris.is_empty();
            for &fid in tris {
                for &v in &mesh.faces[fid] {
                    if !d_tip[v].is_finite() {
                        ok = false;
                        break;
                    }
                    sum += d_tip[v];
                    cnt += 1;
                }
                if !ok {
                    break;
                }
            }
            if ok && cnt > 0 {
                poly_dist[p] = sum / cnt as f64;
            }
        }

        const BINS: usize = 28;
        let mut valid = vec![false; BINS];
        let mut bin_area = vec![0.0f64; BINS];
        let mut bin_perim = vec![0.0f64; BINS];
        let mut bin_med_sdf = vec![0.0f64; BINS];
        let mut bin_ring_verts: Vec<Vec<usize>> = vec![Vec::new(); BINS];
        let mut bin_ring_edges: Vec<Vec<usize>> = vec![Vec::new(); BINS];

        let mut in_comp = vec![0usize; poly_count];
        let mut stamp = 0usize;

        for b in 2..(BINS - 1) {
            let r_b = ((b + 1) as f64 / BINS as f64) * max_r;
            stamp += 1;
            let mut q = VecDeque::new();
            let mut comp_polys = Vec::new();
            let mut area_sum = 0.0f64;
            for &sp in &vert_polys[ext_v] {
                if poly_dist[sp] <= r_b && in_comp[sp] != stamp {
                    in_comp[sp] = stamp;
                    q.push_back(sp);
                }
            }
            let mut aborted = false;
            while let Some(p) = q.pop_front() {
                comp_polys.push(p);
                area_sum += quad_graph.poly_areas[p];
                if area_sum > 0.36 * total_mesh_area {
                    aborted = true;
                    break;
                }
                for &(nbr_p, _) in &poly_adj[p] {
                    if poly_dist[nbr_p] <= r_b && in_comp[nbr_p] != stamp {
                        in_comp[nbr_p] = stamp;
                        q.push_back(nbr_p);
                    }
                }
            }
            if aborted || comp_polys.len() < 4 {
                if aborted {
                    break;
                }
                continue;
            }

            let mut sep_edges: Vec<usize> = Vec::new();
            let mut seen_e: HashSet<usize> = HashSet::default();
            let mut total_bnd_len = 0.0f64;
            for &p in &comp_polys {
                for &fid in &quad_graph.poly_tris[p] {
                    for corner in 0..3 {
                        let eid = mesh.face_edge_indices[fid][corner];
                        let edge = &mesh.edges[eid];
                        if edge.is_locked_interior {
                            continue;
                        }
                        if edge.is_boundary || edge.is_non_manifold {
                            if seen_e.insert(eid) {
                                total_bnd_len += edge.length;
                            }
                            continue;
                        }
                        if let (Some(p0), Some(p1)) = quad_graph.edge_polys[eid] {
                            let c0 = in_comp[p0] == stamp;
                            let c1 = in_comp[p1] == stamp;
                            if c0 != c1 && seen_e.insert(eid) {
                                total_bnd_len += edge.length;
                                sep_edges.push(eid);
                            }
                        }
                    }
                }
            }
            if total_bnd_len <= 1e-8 || sep_edges.len() < 4 {
                continue;
            }

            let cycles = extract_simple_closed_cycles(mesh, &sep_edges);
            let best_cycle = cycles
                .into_iter()
                .map(|(verts, edges)| {
                    let plen: f64 = edges.iter().map(|&eid| mesh.edges[eid].length).sum();
                    (plen, verts, edges)
                })
                .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

            let Some((main_perim, main_verts, main_edges)) = best_cycle else {
                continue;
            };
            if main_perim < 0.85 * total_bnd_len || main_edges.len() < 4 {
                continue;
            }

            let mut sdfs: Vec<f64> = main_verts.iter().map(|&v| sdf[v]).collect();
            sdfs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

            valid[b] = true;
            bin_area[b] = area_sum;
            bin_perim[b] = main_perim;
            bin_med_sdf[b] = sdfs[sdfs.len() / 2];
            bin_ring_verts[b] = main_verts;
            bin_ring_edges[b] = main_edges;
        }

        // 1. Detect branch root `b_root`: radius-normalized cross-section perimeter/area/SDF jump into torso/pelvis.
        let mut jump_scores = vec![0.0f64; BINS];
        let mut max_jump_score = 0.0f64;
        for b in 5..(BINS - 3) {
            if !valid[b]
                || bin_area[b] < 0.025 * total_mesh_area
                || bin_area[b] > 0.28 * total_mesh_area
                || bin_perim[b] <= 1e-6
            {
                continue;
            }
            let r_b = (b + 1) as f64;
            let norm_r2 = if valid[b + 2] {
                (bin_perim[b + 2] / (r_b + 2.0)) / (bin_perim[b] / r_b)
            } else {
                1.0
            };
            let norm_r3 = if valid[b + 3] {
                (bin_perim[b + 3] / (r_b + 3.0)) / (bin_perim[b] / r_b)
            } else {
                1.0
            };
            let sdf_jump = if valid[b + 2] && bin_med_sdf[b] > 1e-5 {
                (bin_med_sdf[b + 2] - bin_med_sdf[b]) / bin_med_sdf[b]
            } else {
                0.0
            };
            if !(norm_r2 >= 1.18 || norm_r3 >= 1.24 || (sdf_jump >= 0.35 && norm_r2 >= 1.08)) {
                continue;
            }
            let score = (norm_r2 - 1.0).max(0.0) * 1.8
                + (norm_r3 - 1.0).max(0.0) * 1.0
                + sdf_jump.max(0.0) * 0.8;
            jump_scores[b] = score;
            max_jump_score = max_jump_score.max(score);
        }

        let mut best_root_bin = None;
        if max_jump_score > 0.0 {
            for b in 5..(BINS - 3) {
                if jump_scores[b] >= 0.72 * max_jump_score
                    && jump_scores[b] >= jump_scores[b - 1]
                    && jump_scores[b] >= jump_scores[b + 1]
                {
                    best_root_bin = Some(b);
                    break;
                }
            }
            if best_root_bin.is_none() {
                best_root_bin = (5..(BINS - 3))
                    .filter(|&b| jump_scores[b] > 0.0)
                    .max_by(|&a, &b| {
                        jump_scores[a]
                            .partial_cmp(&jump_scores[b])
                            .unwrap_or(Ordering::Equal)
                    });
            }
        }

        let mut target_bins: Vec<(usize, f64)> = Vec::new();
        if let Some(b_root) = best_root_bin {
            target_bins.push((b_root, 2.05));
        }

        // 2. Bottleneck pinch detector: captures Neck pinches on bulbous heads AND Wrist/Ankle on limbs.
        let search_hi = best_root_bin.unwrap_or(BINS - 3).saturating_sub(2);
        let mut best_pinch_bin = None;
        let mut best_pinch_val = 0.0f64;
        for b in 4..search_hi {
            if !valid[b]
                || bin_area[b] < 0.014 * total_mesh_area
                || bin_area[b] > 0.24 * total_mesh_area
                || bin_perim[b] <= 1e-6
            {
                continue;
            }
            let prev_max = [b.saturating_sub(2), b - 1]
                .into_iter()
                .filter(|&idx| valid[idx])
                .map(|idx| bin_perim[idx])
                .fold(0.0f64, f64::max);
            let next_max = [b + 2, b + 3]
                .into_iter()
                .filter(|&idx| idx < BINS && valid[idx])
                .map(|idx| bin_perim[idx])
                .fold(0.0f64, f64::max);
            if prev_max <= 0.0 || next_max <= 0.0 {
                continue;
            }
            if prev_max >= 1.10 * bin_perim[b] && next_max >= 1.10 * bin_perim[b] {
                let pinch = (prev_max.min(next_max) - bin_perim[b]) / bin_perim[b];
                if pinch > best_pinch_val {
                    best_pinch_val = pinch;
                    best_pinch_bin = Some(b);
                }
            }
        }
        if let Some(b_pinch) = best_pinch_bin {
            let pinch_bonus = if bin_area[b_pinch] >= 0.055 * total_mesh_area {
                2.05
            } else {
                1.55
            };
            target_bins.push((b_pinch, pinch_bonus));
        }

        for (b, bonus) in target_bins {
            if !valid[b] {
                continue;
            }
            if let Some(snapped) = snap_ring_to_quad_loop(
                mesh,
                quad_graph,
                sym,
                &bin_ring_verts[b],
                &bin_ring_edges[b],
                edge_vis,
                cut_costs,
                x_center,
            ) {
                out_loops.push((snapped, bonus));
            }
        }
    }

    out_loops
}

/// Scores and selects disjoint closed anatomical joint loops respecting `target_islands` and
/// `min_island_faces`, enforcing bilateral symmetry when `sym.active`.
fn select_anatomical_joint_loops(
    mesh: &PreparedMesh,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    sdf: &[f64],
    edge_vis: &[f64],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> HashSet<usize> {
    let min_polys = config.min_island_faces.max(6);
    let poly_count = quad_graph.poly_count;
    if poly_count < min_polys * 2 {
        return HashSet::default();
    }

    // Build polygon adjacency across non-locked manifold interior edges.
    let mut poly_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); poly_count];
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold {
            continue;
        }
        if let (Some(p0), Some(p1)) = quad_graph.edge_polys[eid] {
            if p0 != p1 {
                poly_adj[p0].push((p1, eid));
                poly_adj[p1].push((p0, eid));
            }
        }
    }

    let mut forced_cuts: HashSet<usize> = HashSet::default();
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_forced_seam && !edge.is_locked_interior {
            forced_cuts.insert(eid);
        }
    }

    // Count initial connected polygon components under forced seams.
    let mut poly_comp = vec![usize::MAX; poly_count];
    let mut comp_poly_counts = Vec::new();
    let mut q = VecDeque::new();
    for seed in 0..poly_count {
        if poly_comp[seed] != usize::MAX {
            continue;
        }
        let cid = comp_poly_counts.len();
        poly_comp[seed] = cid;
        q.push_back(seed);
        let mut cnt = 0usize;
        while let Some(p) = q.pop_front() {
            cnt += 1;
            for &(np, eid) in &poly_adj[p] {
                if !forced_cuts.contains(&eid) && poly_comp[np] == usize::MAX {
                    poly_comp[np] = cid;
                    q.push_back(np);
                }
            }
        }
        comp_poly_counts.push(cnt);
    }

    let initial_comp_count = comp_poly_counts.len();
    if config.target_islands >= 1 && initial_comp_count >= config.target_islands {
        return HashSet::default();
    }

    let total_mesh_area: f64 = quad_graph.poly_areas.iter().sum::<f64>().max(1e-12);
    let min_area_frac = if config.target_islands == 0 {
        0.008
    } else {
        0.003
    };
    let min_small_area = min_area_frac * total_mesh_area;

    // Gather natural + bridged closed candidate loops and deduplicate by sorted edge IDs.
    let nat_loops = quad_graph.trace_natural_closed_loops(mesh);
    let bridged_loops = discover_bridged_joint_loops(
        mesh,
        quad_graph,
        sym,
        &poly_adj,
        total_mesh_area,
        sdf,
        edge_vis,
        cut_costs,
    );
    let nat_count = nat_loops.len();
    let mut raw_loops: Vec<(Vec<usize>, f64)> =
        nat_loops.into_iter().map(|e| (e, 0.0)).collect();
    raw_loops.extend(bridged_loops);

    let canonical_loop_sig = |edges: &[usize]| -> Vec<usize> {
        let mut sig_a = edges.to_vec();
        sig_a.sort_unstable();
        if sym.active {
            if let Some(mut sig_b) = sym.mirror_edge_set(edges) {
                sig_b.sort_unstable();
                if sig_b < sig_a {
                    return sig_b;
                }
            }
        }
        sig_a
    };

    let mut seen_sigs: HashSet<Vec<usize>> = HashSet::default();
    let mut bridged_bonus_by_sig: HashMap<Vec<usize>, f64> = HashMap::default();
    let mut nat_stack_entries: Vec<(Vec<usize>, usize, f64, bool)> = Vec::new();
    let mut candidate_sigs: Vec<Vec<usize>> = Vec::new();
    let mut candidates: Vec<CandidateJointLoop> = Vec::new();

    for (raw_idx, (mut loop_edges, bridged_bonus)) in raw_loops.into_iter().enumerate() {
        let is_natural = raw_idx < nat_count;
        if loop_edges.len() < 4 || loop_edges.len() > 360 {
            continue;
        }
        if loop_edges
            .iter()
            .any(|&eid| mesh.edges[eid].is_forced_seam || mesh.edges[eid].is_boundary)
        {
            continue;
        }
        let mut sig = loop_edges.clone();
        sig.sort_unstable();
        sig.dedup();
        if sig.len() != loop_edges.len() {
            continue;
        }
        let canon_sig = canonical_loop_sig(&loop_edges);
        if !is_natural && bridged_bonus > 0.0 {
            bridged_bonus_by_sig
                .entry(canon_sig.clone())
                .and_modify(|v| *v = v.max(bridged_bonus))
                .or_insert(bridged_bonus);
        }
        if !seen_sigs.insert(canon_sig.clone()) {
            continue;
        }

        let (Some(seed_p0), Some(_)) = quad_graph.edge_polys[loop_edges[0]] else {
            continue;
        };
        let cid = poly_comp[seed_p0];
        let region_total = comp_poly_counts[cid];
        if region_total < min_polys * 2 {
            continue;
        }

        let loop_set: HashSet<usize> = loop_edges.iter().copied().collect();
        let Some((small_polys, _)) = check_separating_loop(
            mesh,
            quad_graph,
            &poly_adj,
            region_total,
            &loop_set,
            &forced_cuts,
            loop_edges[0],
        ) else {
            continue;
        };
        let other_cnt = region_total.saturating_sub(small_polys.len());
        if small_polys.len() < min_polys || other_cnt < min_polys {
            continue;
        }

        let small_set: HashSet<usize> = small_polys.iter().copied().collect();
        let small_area: f64 = small_polys.iter().map(|&p| quad_graph.poly_areas[p]).sum();
        if small_area < min_small_area || (total_mesh_area - small_area) < min_small_area {
            continue;
        }
        let mut perim = 0.0f64;
        let mut concav_sum = 0.0f64;
        let mut vis_sum = 0.0f64;
        for &eid in &loop_edges {
            let edge = &mesh.edges[eid];
            perim += edge.length;
            vis_sum += edge_vis[eid] * edge.length;
            let concav = (-edge.signed_dihedral_deg).max(0.0);
            concav_sum += concav * edge.length;
        }
        if perim <= 1e-8 {
            continue;
        }
        let compactness = (small_area / (perim * perim)).clamp(0.0, 2.5);
        if compactness < 0.075 {
            continue;
        }

        // Loop verts, SDF ring/inside/outside transition, PCA planarity, and quad-loop purity.
        let loop_verts = loop_edge_vertices(mesh, &loop_edges);
        let mut loop_vset: HashSet<usize> = loop_verts.iter().copied().collect();
        let sdf_ring: f64 = loop_verts.iter().map(|&v| sdf[v]).sum::<f64>()
            / loop_verts.len().max(1) as f64;

        let mut in_verts: HashSet<usize> = HashSet::default();
        let mut out_verts: HashSet<usize> = HashSet::default();
        for &eid in &loop_edges {
            if let (Some(pa), Some(pb)) = quad_graph.edge_polys[eid] {
                for &p in &[pa, pb] {
                    let target_set = if small_set.contains(&p) {
                        &mut in_verts
                    } else {
                        &mut out_verts
                    };
                    for &(_, nbr_eid) in &poly_adj[p] {
                        if !loop_set.contains(&nbr_eid) {
                            let ne = &mesh.edges[nbr_eid];
                            if !loop_vset.contains(&ne.vertex_a) {
                                target_set.insert(ne.vertex_a);
                            }
                            if !loop_vset.contains(&ne.vertex_b) {
                                target_set.insert(ne.vertex_b);
                            }
                        }
                    }
                }
            }
        }
        let mean_sdf = |vs: &HashSet<usize>| -> f64 {
            if vs.is_empty() {
                sdf_ring
            } else {
                vs.iter().map(|&v| sdf[v]).sum::<f64>() / vs.len() as f64
            }
        };
        let sdf_in = mean_sdf(&in_verts);
        let sdf_out = mean_sdf(&out_verts);
        let sdf_jump = ((sdf_out - sdf_in).abs() / sdf_ring.max(1e-5)).min(3.0);
        let sdf_pinch = ((sdf_in.min(sdf_out) - sdf_ring) / sdf_in.min(sdf_out).max(1e-5))
            .clamp(0.0, 2.0);
        let concavity = ((concav_sum / perim) / 30.0).min(1.5);
        let occlusion = (1.0 - vis_sum / perim).clamp(0.0, 1.0);

        // PCA planarity of loop vertices.
        let mut mean_p = [0.0f64; 3];
        for &v in &loop_verts {
            mean_p = add3(mean_p, mesh.positions[v]);
        }
        mean_p = scale3(mean_p, 1.0 / loop_verts.len().max(1) as f64);
        let mut cov = [[0.0f64; 3]; 3];
        for &v in &loop_verts {
            let d = sub3(mesh.positions[v], mean_p);
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += d[r] * d[c];
                }
            }
        }
        let eig = symmetric_eigen_3x3(cov);
        let var_sum = (eig[0].0 + eig[1].0 + eig[2].0).max(1e-12);
        let planarity = (1.0 - (eig[0].0 / var_sum) * 3.0).clamp(0.0, 1.0);

        // Straight quad-loop purity along the loop edges.
        let mut adj_in_loop: HashMap<usize, Vec<usize>> = HashMap::default();
        for &eid in &loop_edges {
            let edge = &mesh.edges[eid];
            adj_in_loop.entry(edge.vertex_a).or_default().push(eid);
            adj_in_loop.entry(edge.vertex_b).or_default().push(eid);
        }
        let mut straight_cnt = 0usize;
        let mut total_junc = 0usize;
        for (&v, es) in &adj_in_loop {
            if es.len() == 2 {
                total_junc += 1;
                if quad_graph.opposite_edge(v, es[0]) == Some(es[1]) {
                    straight_cnt += 1;
                }
            }
        }
        let loop_purity = if total_junc > 0 {
            straight_cnt as f64 / total_junc as f64
        } else {
            0.0
        };

        let mut is_self_sym = false;
        let mut adds_charts = 1usize;
        let mut mirror_edges_opt = None;

        if sym.active {
            let Some(mut mir_edges) = sym.mirror_edge_set(&loop_edges) else {
                continue;
            };
            let mir_set: HashSet<usize> = mir_edges.iter().copied().collect();
            let overlap = loop_edges.iter().filter(|e| mir_set.contains(e)).count();
            if overlap * 4 >= loop_edges.len() * 3 {
                is_self_sym = true;
                adds_charts = 1;
            } else {
                if loop_edges.iter().any(|e| mir_set.contains(e)) {
                    continue;
                }
                // Canonical order: swap to the lower min-edge side instead of discarding `+X` bridged loops.
                let min_a = loop_edges.iter().copied().min().unwrap_or(0);
                let min_b = mir_edges.iter().copied().min().unwrap_or(0);
                if min_a > min_b {
                    std::mem::swap(&mut loop_edges, &mut mir_edges);
                    loop_vset = loop_edge_vertices(mesh, &loop_edges).into_iter().collect();
                }
                adds_charts = 2;
                mirror_edges_opt = Some(mir_edges);
            }
        }

        if loop_edges.iter().any(|&eid| mesh.edges[eid].seam_cost_mult >= 20.0) {
            continue;
        }
        let mult_mean = loop_edges
            .iter()
            .map(|&eid| mesh.edges[eid].seam_cost_mult)
            .sum::<f64>()
            / (loop_edges.len().max(1) as f64);
        let seam_pref_boost = if mult_mean < 0.99 {
            (1.0 / mult_mean.max(0.15)).min(6.0)
        } else {
            1.0 / mult_mean.max(1.0)
        };

        let area_frac = (small_area / total_mesh_area).clamp(0.005, 0.40);
        let area_weight = area_frac.powf(0.42);
        let score = (0.35 + 1.45 * sdf_jump + 1.25 * sdf_pinch + 0.85 * concavity + 0.45 * occlusion)
            * (0.45 + 0.55 * planarity)
            * (0.40 + 0.60 * loop_purity)
            * compactness.min(1.5).sqrt()
            * area_weight
            * seam_pref_boost;

        if is_natural {
            nat_stack_entries.push((canon_sig.clone(), small_polys.len(), small_area, is_self_sym));
        }
        candidate_sigs.push(canon_sig);
        candidates.push(CandidateJointLoop {
            edges: loop_edges,
            mirror_edges: mirror_edges_opt,
            is_self_symmetric: is_self_sym,
            verts: loop_vset,
            score,
            adds_charts,
        });
    }

    let (tube_bonuses, suppressed_sigs) = compute_tube_stack_bonuses(
        mesh,
        quad_graph,
        &nat_stack_entries,
        total_mesh_area,
        config.seam_bias,
    );
    let mut filtered_candidates: Vec<CandidateJointLoop> = Vec::with_capacity(candidates.len());
    for (mut cand, sig) in candidates.into_iter().zip(candidate_sigs.into_iter()) {
        if let Some(&b_bonus) = bridged_bonus_by_sig.get(&sig) {
            cand.score += b_bonus;
        }
        if let Some(&t_bonus) = tube_bonuses.get(&sig) {
            cand.score += t_bonus;
        }
        if suppressed_sigs.contains(&sig) {
            if config.target_islands == 0 {
                continue;
            }
            cand.score -= 1.5;
        }
        filtered_candidates.push(cand);
    }

    filtered_candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));

    let min_score = if config.target_islands >= 1 {
        0.08
    } else {
        match config.seam_bias {
            0 => 0.10,
            2 => 0.18,
            _ => 0.14,
        }
    };
    let max_joint_cuts = if config.target_islands >= 1 {
        config.target_islands
    } else {
        match config.seam_bias {
            0 => 30,
            2 => 18,
            _ => 22,
        }
    };

    let mut accepted_cuts = HashSet::default();
    let mut blocked_all = forced_cuts;
    let mut near_cut_verts: HashSet<usize> = HashSet::default();
    let mut cur_charts = initial_comp_count;
    let mut active_poly_comp = poly_comp;
    let mut active_comp_counts = comp_poly_counts;
    let mut cuts_taken = 0usize;

    for cand in &filtered_candidates {
        if cand.score < min_score || cuts_taken >= max_joint_cuts {
            break;
        }
        if config.target_islands >= 1 && cur_charts + cand.adds_charts > config.target_islands {
            continue;
        }
        // Tube-band NMS: stay at least 2 hops away from any previously selected joint loop.
        if cand.verts.iter().any(|v| near_cut_verts.contains(v)) {
            continue;
        }
        if cand.edges.iter().any(|eid| blocked_all.contains(eid)) {
            continue;
        }
        if let Some(ref mir) = cand.mirror_edges {
            if mir.iter().any(|eid| blocked_all.contains(eid)) {
                continue;
            }
            let mir_verts = loop_edge_vertices(mesh, mir);
            if mir_verts.iter().any(|v| near_cut_verts.contains(v)) {
                continue;
            }
        }

        // Dynamically re-verify separation under currently accepted cuts.
        let (Some(seed_p0), Some(_)) = quad_graph.edge_polys[cand.edges[0]] else {
            continue;
        };
        let cur_cid = active_poly_comp[seed_p0];
        if !cand.edges.iter().all(|&eid| {
            matches!(
                quad_graph.edge_polys[eid],
                (Some(pa), Some(pb)) if active_poly_comp[pa] == cur_cid && active_poly_comp[pb] == cur_cid
            )
        }) {
            continue;
        }

        let loop_set: HashSet<usize> = cand.edges.iter().copied().collect();
        let Some((small_a, _)) = check_separating_loop(
            mesh,
            quad_graph,
            &poly_adj,
            active_comp_counts[cur_cid],
            &loop_set,
            &blocked_all,
            cand.edges[0],
        ) else {
            continue;
        };
        let width_mult = if config.target_islands >= 1 { 2 } else { 3 };
        let min_side = (cand.edges.len() * width_mult).max(min_polys);
        let rem_a = active_comp_counts[cur_cid].saturating_sub(small_a.len());
        if small_a.len() < min_side || rem_a < min_side {
            continue;
        }

        // Verify twin separation as well if `mirror_edges` is present.
        let mut small_b_opt = None;
        let mut twin_cid_opt = None;
        if let Some(ref mir) = cand.mirror_edges {
            let (Some(m_p0), Some(_)) = quad_graph.edge_polys[mir[0]] else {
                continue;
            };
            let twin_cid = active_poly_comp[m_p0];
            if !mir.iter().all(|&eid| {
                matches!(
                    quad_graph.edge_polys[eid],
                    (Some(pa), Some(pb)) if active_poly_comp[pa] == twin_cid && active_poly_comp[pb] == twin_cid
                )
            }) {
                continue;
            }
            let mir_set: HashSet<usize> = mir.iter().copied().collect();
            let Some((small_b, _)) = check_separating_loop(
                mesh,
                quad_graph,
                &poly_adj,
                active_comp_counts[twin_cid],
                &mir_set,
                &blocked_all,
                mir[0],
            ) else {
                continue;
            };
            let rem_b = active_comp_counts[twin_cid].saturating_sub(small_b.len());
            if twin_cid == cur_cid {
                if active_comp_counts[cur_cid].saturating_sub(small_a.len() + small_b.len())
                    < min_side
                    || small_b.len() < min_side
                {
                    continue;
                }
            } else if small_b.len() < min_side || rem_b < min_side {
                continue;
            }
            small_b_opt = Some(small_b);
            twin_cid_opt = Some(twin_cid);
        }

        // Commit accepted loop (and twin).
        let _ = cand.is_self_symmetric;
        for &eid in &cand.edges {
            accepted_cuts.insert(eid);
            blocked_all.insert(eid);
        }
        let new_cid_a = active_comp_counts.len();
        active_comp_counts[cur_cid] -= small_a.len();
        active_comp_counts.push(small_a.len());
        for p in small_a {
            active_poly_comp[p] = new_cid_a;
        }
        cur_charts += 1;

        if let (Some(mir), Some(small_b), Some(twin_cid)) =
            (&cand.mirror_edges, small_b_opt, twin_cid_opt)
        {
            for &eid in mir {
                accepted_cuts.insert(eid);
                blocked_all.insert(eid);
            }
            let new_cid_b = active_comp_counts.len();
            active_comp_counts[twin_cid] -= small_b.len();
            active_comp_counts.push(small_b.len());
            for p in small_b {
                active_poly_comp[p] = new_cid_b;
            }
            cur_charts += 1;
        }

        // Expand 4-hop exclusion zone around accepted loop vertices to avoid parallel bracelets.
        let mut ring_q = VecDeque::new();
        for &v in &cand.verts {
            if near_cut_verts.insert(v) {
                ring_q.push_back((v, 0usize));
            }
        }
        if let Some(ref mir) = cand.mirror_edges {
            for v in loop_edge_vertices(mesh, mir) {
                if near_cut_verts.insert(v) {
                    ring_q.push_back((v, 0usize));
                }
            }
        }
        let max_nms_hop = if config.target_islands == 0 { 4usize } else { 3usize };
        while let Some((v, hop)) = ring_q.pop_front() {
            if hop >= max_nms_hop {
                continue;
            }
            for &eid in &quad_graph.vert_quad_edges[v] {
                let edge = &mesh.edges[eid];
                let w = if edge.vertex_a == v {
                    edge.vertex_b
                } else {
                    edge.vertex_a
                };
                if near_cut_verts.insert(w) {
                    ring_q.push_back((w, hop + 1));
                }
            }
        }
        cuts_taken += 1;
    }

    accepted_cuts
}

/// Public entry point for Loop-First Organic segmentation & opening into topological disks.
pub fn build_organic_disk_charts(
    mesh: &PreparedMesh,
    edge_vis: &[f64],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> (Vec<ChartDisk>, usize) {
    let quad_graph = QuadLoopGraph::build_with_turn_penalty(mesh, config.quad_loop_turn_penalty);
    let sym = XSymmetryMap::build(mesh, config.symmetry_x);

    let mut sym_vis = edge_vis.to_vec();
    let mut sym_costs = cut_costs.to_vec();
    sym.symmetrize_scalar_edges(&mut sym_vis);
    sym.symmetrize_scalar_edges(&mut sym_costs);

    let sdf = compute_vertex_sdf(mesh, &quad_graph, &sym);
    let joint_cuts =
        select_anatomical_joint_loops(mesh, &quad_graph, &sym, &sdf, &sym_vis, &sym_costs, config);

    let mut all_boundary_cuts = joint_cuts;
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_forced_seam && !edge.is_locked_interior {
            all_boundary_cuts.insert(eid);
        }
    }

    // Partition mesh faces across `all_boundary_cuts` into anatomical regions.
    let face_count = mesh.faces.len();
    let mut face_region = vec![usize::MAX; face_count];
    let mut regions: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();
    for seed in 0..face_count {
        if face_region[seed] != usize::MAX {
            continue;
        }
        let rid = regions.len();
        face_region[seed] = rid;
        q.push_back(seed);
        let mut r_faces = Vec::new();
        while let Some(fid) = q.pop_front() {
            r_faces.push(fid);
            for corner in 0..3 {
                let eid = mesh.face_edge_indices[fid][corner];
                if all_boundary_cuts.contains(&eid) {
                    continue;
                }
                if let Some(nbr) = mesh.face_neighbors[fid][corner] {
                    if face_region[nbr] == usize::MAX {
                        face_region[nbr] = rid;
                        q.push_back(nbr);
                    }
                }
            }
        }
        regions.push(r_faces);
    }

    // Pair mirror-twin regions (R+, R-) and identify self-symmetric regions.
    let mut region_twin = vec![None; regions.len()];
    if sym.active {
        for (rid, faces) in regions.iter().enumerate() {
            if region_twin[rid].is_some() {
                continue;
            }
            let mut votes: HashMap<usize, usize> = HashMap::default();
            for &fid in faces {
                if let Some(mfid) = sym.mirror_face[fid] {
                    *votes.entry(face_region[mfid]).or_default() += 1;
                }
            }
            if let Some((&twin_rid, &hits)) = votes.iter().max_by_key(|&(_, &c)| c) {
                if hits * 2 >= faces.len() {
                    region_twin[rid] = Some(twin_rid);
                    region_twin[twin_rid] = Some(rid);
                }
            }
        }
    }

    let mut region_meridian_cuts: Vec<HashSet<usize>> = vec![HashSet::default(); regions.len()];
    let mut processed = vec![false; regions.len()];

    for rid in 0..regions.len() {
        if processed[rid] {
            continue;
        }
        processed[rid] = true;
        let twin_opt = region_twin[rid].filter(|&tr| tr != rid);
        if let Some(tr) = twin_opt {
            processed[tr] = true;
        }

        let r_faces = &regions[rid];
        let is_self_sym_region = sym.active && region_twin[rid] == Some(rid);
        let chosen_cuts = select_organic_meridian_cuts(
            mesh,
            r_faces,
            &quad_graph,
            &sym,
            &sym_vis,
            &sym_costs,
            &all_boundary_cuts,
            is_self_sym_region,
        );

        for eid in chosen_cuts {
            region_meridian_cuts[rid].insert(eid);
            if let Some(tr) = twin_opt {
                if let Some(me) = sym.mirror_edge[eid] {
                    region_meridian_cuts[tr].insert(me);
                }
            }
        }
    }

    let mut charts = Vec::new();
    for (rid, r_faces) in regions.iter().enumerate() {
        let mut group_disks = cut_group_to_disks_with_seed_cuts(
            mesh,
            r_faces,
            &sym_costs,
            &region_meridian_cuts[rid],
            0,
        );
        charts.append(&mut group_disks);
    }
    (charts, 0)
}

/// Loop-aligned SLIM fallback splitter for `organic_mode`: splits distorted charts along an `X=0`
/// midline chord or a straight boundary-to-boundary quad-loop chord instead of raw Voronoi.
pub(crate) fn split_distorted_chart_organic(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    quad_graph: &QuadLoopGraph,
    sym: &XSymmetryMap,
    cut_costs: &[f64],
    min_island_faces: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let min_polys = min_island_faces.max(4);
    let chart_faces: HashSet<usize> = chart.disk.global_faces.iter().copied().collect();
    if chart_faces.len() < min_polys * 2 {
        return None;
    }

    let mut poly_members: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut interior_edges: HashSet<usize> = HashSet::default();
    let mut bnd_verts: Vec<usize> = Vec::new();
    let mut bnd_vert_set: HashSet<usize> = HashSet::default();

    for &fid in &chart.disk.global_faces {
        poly_members
            .entry(quad_graph.face_poly[fid])
            .or_default()
            .push(fid);
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[fid][corner];
            let edge = &mesh.edges[eid];
            let is_cut = edge.is_boundary
                || edge.is_non_manifold
                || mesh.face_neighbors[fid][corner].is_none_or(|n| !chart_faces.contains(&n));
            if is_cut {
                let va = mesh.faces[fid][corner];
                let vb = mesh.faces[fid][(corner + 1) % 3];
                if bnd_vert_set.insert(va) {
                    bnd_verts.push(va);
                }
                if bnd_vert_set.insert(vb) {
                    bnd_verts.push(vb);
                }
            } else if !edge.is_locked_interior {
                interior_edges.insert(eid);
            }
        }
    }
    if poly_members.len() < min_polys * 2 {
        return None;
    }

    let try_chord = |chord_edges: &HashSet<usize>| -> Option<(Vec<usize>, Vec<usize>)> {
        let mut seen = HashSet::default();
        let mut comps = Vec::new();
        for &seed in &chart.disk.global_faces {
            if !seen.insert(seed) {
                continue;
            }
            let mut q = VecDeque::new();
            let mut comp = Vec::new();
            q.push_back(seed);
            while let Some(fid) = q.pop_front() {
                comp.push(fid);
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[fid][corner];
                    if chord_edges.contains(&eid) {
                        continue;
                    }
                    if let Some(nbr) = mesh.face_neighbors[fid][corner] {
                        if chart_faces.contains(&nbr) && seen.insert(nbr) {
                            q.push_back(nbr);
                        }
                    }
                }
            }
            comps.push(comp);
        }
        if comps.len() != 2 {
            return None;
        }
        let polys_a: HashSet<usize> = comps[0].iter().map(|&f| quad_graph.face_poly[f]).collect();
        let polys_b: HashSet<usize> = comps[1].iter().map(|&f| quad_graph.face_poly[f]).collect();
        if polys_a.len() < min_polys || polys_b.len() < min_polys {
            return None;
        }
        Some((comps.swap_remove(0), comps.swap_remove(0)))
    };

    let mut vis_proxy = vec![0.5f64; mesh.edges.len()];
    for (eid, &c) in cut_costs.iter().enumerate() {
        let l = mesh.edges[eid].length.max(1e-8);
        vis_proxy[eid] = (c / l).clamp(0.05, 1.0);
    }

    let bnd_global: Vec<usize> = chart
        .disk
        .boundary_loop
        .iter()
        .filter_map(|&lv| chart.disk.local_to_global_vert.get(lv).copied())
        .collect();

    // 1. Prefer exact or routed X=0 midline chord when chart straddles the symmetry plane.
    if sym.active {
        let mid_chord: HashSet<usize> = interior_edges
            .iter()
            .copied()
            .filter(|&eid| sym.is_midline_edge[eid])
            .collect();
        if !mid_chord.is_empty() {
            if let Some(split) = try_chord(&mid_chord) {
                return Some(split);
            }
        }

        // Check if chart straddles X=0 significantly on both sides despite a small midline gap.
        let mut pos_x_polys = 0usize;
        let mut neg_x_polys = 0usize;
        for fids in poly_members.values() {
            let mut sum_x = 0.0f64;
            for &fid in fids {
                let tri = mesh.faces[fid];
                sum_x += (mesh.positions[tri[0]][0]
                    + mesh.positions[tri[1]][0]
                    + mesh.positions[tri[2]][0])
                    / 3.0;
            }
            if sum_x >= 0.0 {
                pos_x_polys += 1;
            } else {
                neg_x_polys += 1;
            }
        }
        let total_p = poly_members.len();
        if pos_x_polys * 5 >= total_p && neg_x_polys * 5 >= total_p {
            if bnd_global.len() >= 8 {
                let quarter = bnd_global.len() / 4;
                let mut by_abs_x: Vec<(usize, usize, f64)> = bnd_global
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v, mesh.positions[v][0].abs()))
                    .collect();
                by_abs_x.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal));
                if let Some(&(pos_a, v_a, _)) = by_abs_x.first() {
                    if let Some(&(_, v_b, _)) = by_abs_x.iter().find(|&&(pos_b, _, _)| {
                        let sep = pos_a.abs_diff(pos_b).min(bnd_global.len() - pos_a.abs_diff(pos_b));
                        sep >= quarter
                    }) {
                        let s_set: HashSet<usize> = [v_a].into_iter().collect();
                        let t_set: HashSet<usize> = [v_b].into_iter().collect();
                        if let Some(path) = find_quad_loop_cut_path(
                            mesh,
                            quad_graph,
                            &interior_edges,
                            &vis_proxy,
                            cut_costs,
                            &s_set,
                            &t_set,
                            Some(sym),
                        ) {
                            let chord: HashSet<usize> = path.into_iter().collect();
                            if let Some(split) = try_chord(&chord) {
                                return Some(split);
                            }
                        }
                    }
                }
            }

            // Fallback: direct X>=0 / X<0 polygon partition keeping contiguous largest components.
            let mut part_pos = Vec::new();
            let mut part_neg = Vec::new();
            for fids in poly_members.values() {
                let sum_x: f64 = fids
                    .iter()
                    .map(|&fid| {
                        let t = mesh.faces[fid];
                        mesh.positions[t[0]][0] + mesh.positions[t[1]][0] + mesh.positions[t[2]][0]
                    })
                    .sum();
                if sum_x >= 0.0 {
                    part_pos.extend_from_slice(fids);
                } else {
                    part_neg.extend_from_slice(fids);
                }
            }
            if part_pos.len() >= min_polys * 2 && part_neg.len() >= min_polys * 2 {
                return Some((part_pos, part_neg));
            }
        }
    }

    // 2. Evaluate all straight quad-loop boundary-to-boundary chords and pick the lowest-cost cut.
    let mut adj_map: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
    for &eid in &interior_edges {
        let edge = &mesh.edges[eid];
        adj_map
            .entry(edge.vertex_a)
            .or_default()
            .push((edge.vertex_b, eid));
        adj_map
            .entry(edge.vertex_b)
            .or_default()
            .push((edge.vertex_a, eid));
    }

    if bnd_global.len() >= 8 {
        let quarter = bnd_global.len() / 4;
        let mut best_chord: Option<(f64, (Vec<usize>, Vec<usize>))> = None;
        for step in (0..bnd_global.len()).step_by((bnd_global.len() / 12).max(1)) {
            let v_start = bnd_global[step];
            let Some(outs) = adj_map.get(&v_start) else {
                continue;
            };
            for &(next_v, start_eid) in outs {
                if bnd_vert_set.contains(&next_v) {
                    continue;
                }
                let mut chord = HashSet::default();
                chord.insert(start_eid);
                let mut total_cost = cut_costs[start_eid];
                let mut cur_e = start_eid;
                let mut cur_v = next_v;
                let mut hit_bnd = None;
                for _hop in 0..250 {
                    if bnd_vert_set.contains(&cur_v) {
                        hit_bnd = Some(cur_v);
                        break;
                    }
                    let Some(opp_e) = quad_graph.opposite_edge(cur_v, cur_e) else {
                        break;
                    };
                    if !interior_edges.contains(&opp_e) || !chord.insert(opp_e) {
                        break;
                    }
                    total_cost += cut_costs[opp_e];
                    let oe = &mesh.edges[opp_e];
                    cur_v = if oe.vertex_a == cur_v {
                        oe.vertex_b
                    } else {
                        oe.vertex_a
                    };
                    cur_e = opp_e;
                }
                if let Some(end_v) = hit_bnd {
                    if let Some(end_pos) = bnd_global.iter().position(|&bv| bv == end_v) {
                        let arc_sep =
                            end_pos.abs_diff(step).min(bnd_global.len() - end_pos.abs_diff(step));
                        if arc_sep >= quarter && best_chord.as_ref().is_none_or(|b| total_cost < b.0)
                        {
                            if let Some(split) = try_chord(&chord) {
                                best_chord = Some((total_cost, split));
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, split)) = best_chord {
            return Some(split);
        }
    }

    // 3. Fallback: quad-loop Dijkstra between antipodal boundary halves.
    if bnd_global.len() >= 8 {
        let half = bnd_global.len() / 2;
        let q_arc = (bnd_global.len() / 6).max(2);
        let src: HashSet<usize> = bnd_global[..q_arc].iter().copied().collect();
        let tgt: HashSet<usize> = bnd_global[half..(half + q_arc).min(bnd_global.len())]
            .iter()
            .copied()
            .collect();
        if let Some(path) = find_quad_loop_cut_path(
            mesh,
            quad_graph,
            &interior_edges,
            &vis_proxy,
            cut_costs,
            &src,
            &tgt,
            None,
        ) {
            let chord: HashSet<usize> = path.into_iter().collect();
            if let Some(split) = try_chord(&chord) {
                return Some(split);
            }
        }
    }

    None
}
