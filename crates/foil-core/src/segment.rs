use std::cmp::Ordering;
use crate::fast_hash::{HashMap, HashSet};
use std::collections::{BinaryHeap, VecDeque};

use crate::mesh::{add3, cross3, dot3, norm_sq3, normalize3, scale3, sub3, PreparedMesh};
use crate::quad_loops::{QuadLoopGraph, XSymmetryMap};
use crate::UnwrapConfig;

#[derive(Debug, Clone)]
pub struct ChartDisk {
    pub global_faces: Vec<usize>,
    pub local_positions: Vec<[f64; 3]>,
    pub local_faces: Vec<[usize; 3]>,
    pub local_to_global_vert: Vec<usize>,
    pub boundary_loop: Vec<usize>,
    pub local_edge_cut_costs: HashMap<(usize, usize), f64>,
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f64,
    vertex: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.vertex == other.vertex
    }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.vertex.cmp(&other.vertex))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
        }
    }
    fn find(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            self.parent[node] = self.parent[self.parent[node]];
            node = self.parent[node];
        }
        node
    }
    fn union(&mut self, first: usize, second: usize) -> bool {
        let root_a = self.find(first);
        let root_b = self.find(second);
        if root_a == root_b {
            return false;
        }
        self.parent[root_b] = root_a;
        true
    }
}

fn compute_manifold_bilateral_normals(
    mesh: &PreparedMesh,
    sigma_deg: f64,
    max_blend_deg: f64,
) -> (Vec<[f64; 3]>, Vec<bool>) {
    let face_count = mesh.faces.len();
    let mut is_interior_manifold = vec![false; face_count];

    for face_index in 0..face_count {
        if mesh.face_areas[face_index] <= 1e-12 {
            continue;
        }
        let mut clean_manifold = true;
        for corner_index in 0..3 {
            let edge_index = mesh.face_edge_indices[face_index][corner_index];
            let edge = &mesh.edges[edge_index];
            if mesh.face_neighbors[face_index][corner_index].is_none()
                || edge.is_boundary
                || edge.is_non_manifold
                || edge.is_forced_seam
            {
                clean_manifold = false;
                break;
            }
        }
        is_interior_manifold[face_index] = clean_manifold;
    }

    let mut smoothed_normals = mesh.face_normals.clone();
    let sigma_rad = sigma_deg.max(1.0).to_radians();
    let max_blend_cos = max_blend_deg.clamp(1.0, 179.0).to_radians().cos();

    for _pass in 0..2 {
        let mut next_normals = smoothed_normals.clone();
        for face_index in 0..face_count {
            if !is_interior_manifold[face_index] {
                continue;
            }
            let center_normal = smoothed_normals[face_index];
            let mut accum = scale3(center_normal, mesh.face_areas[face_index]);

            for corner_index in 0..3 {
                if let Some(neighbor_index) = mesh.face_neighbors[face_index][corner_index] {
                    if !is_interior_manifold[neighbor_index] {
                        continue;
                    }
                    let neighbor_normal = smoothed_normals[neighbor_index];
                    let cosine = dot3(center_normal, neighbor_normal).clamp(-1.0, 1.0);
                    if cosine >= max_blend_cos {
                        let angle_rad = cosine.acos();
                        let ratio = angle_rad / sigma_rad;
                        let range_weight = (-0.5 * ratio * ratio).exp();
                        let weight = mesh.face_areas[neighbor_index] * range_weight;
                        accum = add3(accum, scale3(neighbor_normal, weight));
                    }
                }
            }

            let accum_norm_sq = norm_sq3(accum);
            if accum_norm_sq > 1e-16 {
                next_normals[face_index] = scale3(accum, 1.0 / accum_norm_sq.sqrt());
            }
        }
        smoothed_normals = next_normals;
    }

    (smoothed_normals, is_interior_manifold)
}

#[inline]
fn effective_crease_deg(
    mesh: &PreparedMesh,
    smoothed_normals: &[[f64; 3]],
    is_interior_manifold: &[bool],
    face_a: usize,
    face_b: usize,
    edge_id: usize,
) -> f64 {
    if is_interior_manifold[face_a] && is_interior_manifold[face_b] {
        dot3(smoothed_normals[face_a], smoothed_normals[face_b])
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    } else {
        mesh.edges[edge_id].signed_dihedral_deg.abs()
    }
}

pub fn build_disk_charts(
    mesh: &PreparedMesh,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Vec<ChartDisk> {
    build_disk_charts_with_stats(mesh, cut_costs, config).0
}

pub fn build_disk_charts_with_stats(
    mesh: &PreparedMesh,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> (Vec<ChartDisk>, usize) {
    build_disk_charts_with_quad_loops(mesh, cut_costs, config, None)
}

pub fn build_disk_charts_with_quad_loops(
    mesh: &PreparedMesh,
    cut_costs: &[f64],
    config: &UnwrapConfig,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
) -> (Vec<ChartDisk>, usize) {
    let face_count = mesh.faces.len();
    let (smoothed_normals, is_interior_manifold) = compute_manifold_bilateral_normals(
        mesh,
        config.normal_smooth_sigma_deg,
        config.normal_smooth_max_deg,
    );
    let mut visited = vec![false; face_count];
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    let hard_crease_deg = config.hard_crease_deg;

    // Step 1: Pre-segment along strong hard creases.
    // For CAD-like components (with dense sharp edges), also break extreme normal-cone bends.
    for seed in 0..face_count {
        if visited[seed] {
            continue;
        }
        let mut comp_faces = Vec::new();
        let mut queue = VecDeque::new();
        visited[seed] = true;
        queue.push_back(seed);
        let mut sharp_count = 0usize;
        let mut interior_count = 0usize;

        while let Some(face_id) = queue.pop_front() {
            comp_faces.push(face_id);
            for corner in 0..3 {
                let edge_id = mesh.face_edge_indices[face_id][corner];
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    interior_count += 1;
                    let is_protected =
                        mesh.edges[edge_id].seam_cost_mult >= 20.0 && !mesh.edges[edge_id].is_forced_seam;
                    let crease_cut = config.enable_hard_surface_segmentation
                        && !is_protected
                        && effective_crease_deg(
                            mesh,
                            &smoothed_normals,
                            &is_interior_manifold,
                            face_id,
                            neighbor,
                            edge_id,
                        ) >= hard_crease_deg;
                    if !mesh.edges[edge_id].is_locked_interior
                        && (mesh.edges[edge_id].is_forced_seam || crease_cut)
                    {
                        sharp_count += 1;
                        continue;
                    }
                    if !visited[neighbor] {
                        visited[neighbor] = true;
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        let is_cad_like = config.enable_hard_surface_segmentation
            && interior_count > 0
            && (sharp_count as f64 / interior_count as f64) >= config.cad_sharp_ratio;
        if is_cad_like && comp_faces.len() > 24 {
            let sub_groups = split_by_normal_cone(
                mesh,
                &comp_faces,
                config.cad_normal_cone_deg.to_radians().cos(),
                hard_crease_deg,
                &smoothed_normals,
                &is_interior_manifold,
            );
            raw_groups.extend(sub_groups);
        } else {
            raw_groups.push(comp_faces);
        }
    }

    let (beveled_groups, bevel_caps_split) = if config.enable_hard_surface_segmentation {
        let mut groups_out = Vec::with_capacity(raw_groups.len());
        let mut split_total = 0usize;
        for group in &raw_groups {
            let (sub_groups, split_caps) = split_beveled_caps(mesh, group, config.bevel_cap_deg);
            split_total += split_caps;
            groups_out.extend(sub_groups);
        }
        (groups_out, split_total)
    } else {
        (raw_groups, 0)
    };

    let mut charts = Vec::new();
    let hard_crease_opt = quad_ctx.map(|_| config.hard_crease_deg);

    if let Some((qg, sym)) = quad_ctx {
        if sym.active && beveled_groups.len() >= 2 {
            let mut face_to_grp = vec![usize::MAX; face_count];
            for (gi, grp) in beveled_groups.iter().enumerate() {
                for &fid in grp {
                    face_to_grp[fid] = gi;
                }
            }
            let mut twin_of = vec![None; beveled_groups.len()];
            for (gi, grp) in beveled_groups.iter().enumerate() {
                if twin_of[gi].is_some() || grp.is_empty() {
                    continue;
                }
                let mut votes: HashMap<usize, usize> = HashMap::default();
                for &fid in grp {
                    if let Some(mf) = sym.mirror_face[fid] {
                        let og = face_to_grp[mf];
                        if og < beveled_groups.len() && og != gi {
                            *votes.entry(og).or_default() += 1;
                        }
                    }
                }
                if let Some((&ti, &hits)) = votes.iter().max_by_key(|&(_, &c)| c) {
                    if twin_of[ti].is_none() && hits * 2 >= grp.len() {
                        twin_of[gi] = Some(ti);
                        twin_of[ti] = Some(gi);
                    }
                }
            }

            let empty_seeds = HashSet::default();
            let mut done = vec![false; beveled_groups.len()];
            for gi in 0..beveled_groups.len() {
                if done[gi] {
                    continue;
                }
                done[gi] = true;
                let group = &beveled_groups[gi];
                let mut group_disks = cut_group_to_disks_with_quad_loops(
                    mesh,
                    group,
                    cut_costs,
                    &empty_seeds,
                    0,
                    Some((qg, sym)),
                    hard_crease_opt,
                );

                if let Some(ti) = twin_of[gi].filter(|&t| !done[t]) {
                    done[ti] = true;
                    let g_set: HashSet<usize> = group.iter().copied().collect();
                    let mut twin_seeds: HashSet<usize> = HashSet::default();
                    for disk in &group_disks {
                        for (local_f, tri) in disk.local_faces.iter().enumerate() {
                            let gf = disk.global_faces[local_f];
                            for corner in 0..3 {
                                let eid = mesh.face_edge_indices[gf][corner];
                                let edge = &mesh.edges[eid];
                                if edge.is_locked_interior || edge.is_forced_seam || edge.is_boundary
                                {
                                    continue;
                                }
                                let both_in = mesh.face_neighbors[gf][corner]
                                    .is_some_and(|nf| g_set.contains(&nf));
                                if !both_in {
                                    continue;
                                }
                                // Check whether this edge was cut inside `disk`.
                                let va = tri[corner];
                                let vb = tri[(corner + 1) % 3];
                                let mut occ = 0usize;
                                for &d_tri in &disk.local_faces {
                                    for dc in 0..3 {
                                        let a = d_tri[dc];
                                        let b = d_tri[(dc + 1) % 3];
                                        if (a == va && b == vb) || (a == vb && b == va) {
                                            occ += 1;
                                        }
                                    }
                                }
                                if occ == 1 {
                                    if let Some(me) = sym.mirror_edge[eid] {
                                        twin_seeds.insert(me);
                                    }
                                }
                            }
                        }
                    }
                    let mut twin_disks = cut_group_to_disks_with_quad_loops(
                        mesh,
                        &beveled_groups[ti],
                        cut_costs,
                        &twin_seeds,
                        0,
                        Some((qg, sym)),
                        hard_crease_opt,
                    );
                    charts.append(&mut twin_disks);
                }

                charts.append(&mut group_disks);
            }
            return (charts, bevel_caps_split);
        }
    }

    let empty_seeds = HashSet::default();
    for group in &beveled_groups {
        let mut group_disks = cut_group_to_disks_with_quad_loops(
            mesh,
            group,
            cut_costs,
            &empty_seeds,
            0,
            quad_ctx,
            hard_crease_opt,
        );
        charts.append(&mut group_disks);
    }
    (charts, bevel_caps_split)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TubularAxisInfo {
    pub evals: [f64; 3],
    pub axis: [f64; 3],
    pub wall_area_frac: f64,
    pub wrap_frac: f64,
    pub height_to_radius: f64,
}

/// Jacobi diagonalization of a 3x3 symmetric matrix, returning `(eigenvalue, unit_eigenvector)`
/// sorted by eigenvalue ascending.
pub(crate) fn symmetric_eigen_3x3(mut mat: [[f64; 3]; 3]) -> [(f64, [f64; 3]); 3] {
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..30 {
        let mut changed = false;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = mat[p][q];
            if apq.abs() <= 1e-14 {
                continue;
            }
            changed = true;
            let tau = (mat[q][q] - mat[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            mat[p][p] -= t * apq;
            mat[q][q] += t * apq;
            mat[p][q] = 0.0;
            mat[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = c * mat[r][p] - s * mat[r][q];
            let arq = s * mat[r][p] + c * mat[r][q];
            mat[r][p] = arp;
            mat[p][r] = arp;
            mat[r][q] = arq;
            mat[q][r] = arq;

            for k in 0..3 {
                let vp = c * vecs[p][k] - s * vecs[q][k];
                let vq = s * vecs[p][k] + c * vecs[q][k];
                vecs[p][k] = vp;
                vecs[q][k] = vq;
            }
        }
        if !changed {
            break;
        }
    }

    let mut pairs = [
        (mat[0][0], normalize3(vecs[0]).0),
        (mat[1][1], normalize3(vecs[1]).0),
        (mat[2][2], normalize3(vecs[2]).0),
    ];
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    pairs
}

pub(crate) fn analyze_tubular_axis(mesh: &PreparedMesh, faces: &[usize]) -> Option<TubularAxisInfo> {
    if faces.len() < 12 {
        return None;
    }
    let mut cov = [[0.0f64; 3]; 3];
    let mut total_area = 0.0f64;
    for &fid in faces {
        let a = mesh.face_areas[fid];
        if a <= 1e-12 {
            continue;
        }
        let n = mesh.face_normals[fid];
        total_area += a;
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += a * n[r] * n[c];
            }
        }
    }
    if total_area <= 1e-12 {
        return None;
    }
    for r in 0..3 {
        for c in 0..3 {
            cov[r][c] /= total_area;
        }
    }

    let eig = symmetric_eigen_3x3(cov);
    let evals = [eig[0].0, eig[1].0, eig[2].0];
    let axis = eig[0].1;
    let ref_vec = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let (u_ax, u_len) = normalize3(cross3(axis, ref_vec));
    if u_len <= 1e-12 {
        return None;
    }
    let (v_ax, _) = normalize3(cross3(axis, u_ax));

    let mut wall_area = 0.0f64;
    let mut az_bins = [false; 16];
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    let mut rad_centroid = [0.0f64; 3];
    let mut centers: Vec<([f64; 3], f64)> = Vec::with_capacity(faces.len());

    for &fid in faces {
        let a = mesh.face_areas[fid];
        if a <= 1e-12 {
            continue;
        }
        let n = mesh.face_normals[fid];
        if dot3(n, axis).abs() < 0.60 {
            wall_area += a;
            let phi = dot3(n, v_ax).atan2(dot3(n, u_ax));
            let bin = (((phi + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)) * 16.0)
                .floor() as isize;
            az_bins[(bin.rem_euclid(16)) as usize] = true;
        }

        let tri = mesh.faces[fid];
        let c = scale3(
            add3(
                add3(mesh.positions[tri[0]], mesh.positions[tri[1]]),
                mesh.positions[tri[2]],
            ),
            1.0 / 3.0,
        );
        let h = dot3(c, axis);
        h_min = h_min.min(h);
        h_max = h_max.max(h);
        let rad = sub3(c, scale3(axis, h));
        rad_centroid = add3(rad_centroid, scale3(rad, a));
        centers.push((rad, a));
    }

    let rad_mean_vec = scale3(rad_centroid, 1.0 / total_area);
    let mut radial_sum = 0.0f64;
    for (rad, a) in centers {
        let d = norm_sq3(sub3(rad, rad_mean_vec)).sqrt();
        radial_sum += d * a;
    }
    let mean_r = (radial_sum / total_area).max(1e-8);
    let height_to_radius = (h_max - h_min).max(0.0) / mean_r;
    let wrap_bins = az_bins.iter().filter(|&&b| b).count();

    Some(TubularAxisInfo {
        evals,
        axis,
        wall_area_frac: wall_area / total_area,
        wrap_frac: wrap_bins as f64 / 16.0,
        height_to_radius,
    })
}

/// Splits flat circular caps connected across multi-ring smooth bevels on tubular/cup
/// components (`chi == 1, bnd_loops == 1` or closed axisymmetric `chi == 2, bnd_loops == 0`).
fn split_beveled_caps(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    bevel_cap_deg: f64,
) -> (Vec<Vec<usize>>, usize) {
    if comp_faces.len() < 24 {
        return (vec![comp_faces.to_vec()], 0);
    }

    let mut poly_slots: HashMap<u32, usize> = HashMap::default();
    let mut poly_tris: Vec<Vec<usize>> = Vec::new();
    for &fid in comp_faces {
        let gid = mesh.face_groups[fid];
        let slot = if let Some(&s) = poly_slots.get(&gid) {
            s
        } else {
            let s = poly_tris.len();
            poly_slots.insert(gid, s);
            poly_tris.push(Vec::new());
            s
        };
        poly_tris[slot].push(fid);
    }
    let poly_count = poly_tris.len();
    if poly_count < 24 {
        return (vec![comp_faces.to_vec()], 0);
    }

    let comp_face_set: HashSet<usize> = comp_faces.iter().copied().collect();
    let mut vert_set: HashSet<usize> = HashSet::default();
    let mut edge_set: HashSet<usize> = HashSet::default();
    let mut bnd_adj: HashMap<usize, Vec<usize>> = HashMap::default();

    for &fid in comp_faces {
        let tri = mesh.faces[fid];
        vert_set.extend(tri);
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[fid][corner];
            edge_set.insert(eid);
            let is_comp_interior = mesh.face_neighbors[fid][corner].is_some_and(|nbr| {
                comp_face_set.contains(&nbr) && !mesh.edges[eid].is_forced_seam
            });
            if !is_comp_interior {
                let va = mesh.faces[fid][corner];
                let vb = mesh.faces[fid][(corner + 1) % 3];
                bnd_adj.entry(va).or_default().push(vb);
                bnd_adj.entry(vb).or_default().push(va);
            }
        }
    }

    let mut bnd_seen: HashSet<usize> = HashSet::default();
    let mut bnd_loops = 0usize;
    let mut bnd_starts: Vec<usize> = bnd_adj.keys().copied().collect();
    bnd_starts.sort_unstable();
    for start in bnd_starts {
        if !bnd_seen.insert(start) {
            continue;
        }
        bnd_loops += 1;
        let mut q = VecDeque::new();
        q.push_back(start);
        while let Some(v) = q.pop_front() {
            if let Some(nbrs) = bnd_adj.get(&v) {
                for &nxt in nbrs {
                    if bnd_seen.insert(nxt) {
                        q.push_back(nxt);
                    }
                }
            }
        }
    }

    let chi = vert_set.len() as isize - edge_set.len() as isize + comp_faces.len() as isize;
    let Some(tubular) = analyze_tubular_axis(mesh, comp_faces) else {
        return (vec![comp_faces.to_vec()], 0);
    };

    let is_cup = bnd_loops == 1 && chi == 1;
    let is_closed_cylinder = bnd_loops == 0
        && chi == 2
        && tubular.evals[1] / tubular.evals[2].max(1e-12) >= 0.75
        && tubular.evals[0] <= 0.22;
    let is_tubular_like = tubular.evals[1] >= 0.25
        && tubular.evals[2] >= 0.25
        && tubular.evals[0] <= 0.30
        && tubular.wall_area_frac >= 0.40
        && tubular.wrap_frac >= 0.75;
    if !(is_tubular_like && (is_cup || is_closed_cylinder)) {
        return (vec![comp_faces.to_vec()], 0);
    }

    let mut poly_normals = vec![[0.0, 0.0, 0.0]; poly_count];
    let mut poly_areas = vec![0.0f64; poly_count];
    for (slot, tris) in poly_tris.iter().enumerate() {
        let mut sum_n = [0.0, 0.0, 0.0];
        let mut sum_a = 0.0f64;
        for &fid in tris {
            let a = mesh.face_areas[fid];
            sum_a += a;
            sum_n = add3(sum_n, scale3(mesh.face_normals[fid], a));
        }
        poly_normals[slot] = normalize3(sum_n).0;
        poly_areas[slot] = sum_a;
    }

    let mut poly_adj: Vec<Vec<(usize, Vec<usize>)>> = vec![Vec::new(); poly_count];
    let mut poly_edge_map: Vec<HashMap<usize, Vec<usize>>> = vec![HashMap::default(); poly_count];
    for (slot, tris) in poly_tris.iter().enumerate() {
        for &fid in tris {
            for corner in 0..3 {
                let eid = mesh.face_edge_indices[fid][corner];
                if mesh.edges[eid].is_locked_interior || mesh.edges[eid].is_forced_seam {
                    continue;
                }
                if let Some(nbr_f) = mesh.face_neighbors[fid][corner] {
                    if let Some(&nbr_slot) = poly_slots.get(&mesh.face_groups[nbr_f]) {
                        if nbr_slot != slot {
                            poly_edge_map[slot].entry(nbr_slot).or_default().push(eid);
                        }
                    }
                }
            }
        }
    }
    for (slot, nbrs) in poly_edge_map.into_iter().enumerate() {
        let mut list: Vec<(usize, Vec<usize>)> = nbrs.into_iter().collect();
        list.sort_unstable_by_key(|(nbr_slot, _)| *nbr_slot);
        poly_adj[slot] = list;
    }

    let mut vert_to_polys: HashMap<usize, Vec<usize>> = HashMap::default();
    for (slot, tris) in poly_tris.iter().enumerate() {
        for &fid in tris {
            for &v in &mesh.faces[fid] {
                let list = vert_to_polys.entry(v).or_default();
                if !list.contains(&slot) {
                    list.push(slot);
                }
            }
        }
    }

    let mut active_poly = vec![true; poly_count];
    let mut out_groups: Vec<Vec<usize>> = Vec::new();
    let mut caps_split = 0usize;

    for sign in [1.0f64, -1.0f64] {
        let rem_count = active_poly.iter().filter(|&&a| a).count();
        if rem_count < 20 {
            break;
        }

        // Compute outer boundary vertices of the remaining active polygons.
        let mut rem_face_set: HashSet<usize> = HashSet::default();
        for (slot, &is_act) in active_poly.iter().enumerate() {
            if is_act {
                rem_face_set.extend(poly_tris[slot].iter().copied());
            }
        }
        let mut outer_bnd_verts: HashSet<usize> = HashSet::default();
        for &fid in &rem_face_set {
            for corner in 0..3 {
                let eid = mesh.face_edge_indices[fid][corner];
                let is_int = mesh.face_neighbors[fid][corner].is_some_and(|nbr| {
                    rem_face_set.contains(&nbr) && !mesh.edges[eid].is_forced_seam
                });
                if !is_int {
                    outer_bnd_verts.insert(mesh.faces[fid][corner]);
                    outer_bnd_verts.insert(mesh.faces[fid][(corner + 1) % 3]);
                }
            }
        }

        // Seed core flat polygons along `sign * axis`, refine `cap_n`, then grow across low-tilt rings.
        let mut seed_visited = vec![false; poly_count];
        let mut best_seed: Option<(Vec<usize>, [f64; 3])> = None;
        for thresh in [0.80f64, 0.707] {
            seed_visited.fill(false);
            for start in 0..poly_count {
                if !active_poly[start]
                    || seed_visited[start]
                    || sign * dot3(poly_normals[start], tubular.axis) < thresh
                {
                    continue;
                }
                let mut core = Vec::new();
                let mut q = VecDeque::new();
                seed_visited[start] = true;
                q.push_back(start);
                let mut touches_outer = false;
                while let Some(u) = q.pop_front() {
                    core.push(u);
                    for &fid in &poly_tris[u] {
                        if mesh.faces[fid].iter().any(|v| outer_bnd_verts.contains(v)) {
                            touches_outer = true;
                        }
                    }
                    for (nbr, _) in &poly_adj[u] {
                        if active_poly[*nbr]
                            && !seed_visited[*nbr]
                            && sign * dot3(poly_normals[*nbr], tubular.axis) >= thresh
                        {
                            seed_visited[*nbr] = true;
                            q.push_back(*nbr);
                        }
                    }
                }
                if !touches_outer
                    && core.len() >= 8
                    && core.len() * 3 <= rem_count * 2
                    && best_seed.as_ref().is_none_or(|b| core.len() > b.0.len())
                {
                    let mut n_sum = [0.0, 0.0, 0.0];
                    for &u in &core {
                        n_sum = add3(n_sum, scale3(poly_normals[u], poly_areas[u]));
                    }
                    best_seed = Some((core, normalize3(n_sum).0));
                }
            }
            if best_seed.is_some() {
                break;
            }
        }

        let Some((core_cap, cap_n)) = best_seed else {
            continue;
        };

        // Grow cap outward across low-dihedral interior edges relative to refined `cap_n`.
        let mut base_cap_set: HashSet<usize> = core_cap.iter().copied().collect();
        let mut grow_q: VecDeque<usize> = core_cap.into_iter().collect();
        while let Some(u) = grow_q.pop_front() {
            for (nbr, eids) in &poly_adj[u] {
                if !active_poly[*nbr] || base_cap_set.contains(nbr) {
                    continue;
                }
                let max_edge_dih = eids
                    .iter()
                    .map(|&eid| mesh.edges[eid].signed_dihedral_deg.abs())
                    .fold(0.0f64, f64::max);
                if dot3(poly_normals[*nbr], cap_n) >= 0.65 && max_edge_dih < 25.0 {
                    let touches_out = poly_tris[*nbr]
                        .iter()
                        .any(|&fid| mesh.faces[fid].iter().any(|v| outer_bnd_verts.contains(v)));
                    if !touches_out {
                        base_cap_set.insert(*nbr);
                        grow_q.push_back(*nbr);
                    }
                }
            }
        }

        // Fan-pole closure: never split a flat vertex fan across its center pole.
        let close_flat_fan_poles = |polys: &mut Vec<usize>| {
            let mut pset: HashSet<usize> = polys.iter().copied().collect();
            loop {
                let mut added = false;
                let mut touched_verts: HashSet<usize> = HashSet::default();
                for &u in polys.iter() {
                    for &fid in &poly_tris[u] {
                        touched_verts.extend(mesh.faces[fid]);
                    }
                }
                for v in touched_verts {
                    if outer_bnd_verts.contains(&v) {
                        continue;
                    }
                    let Some(inc) = vert_to_polys.get(&v) else {
                        continue;
                    };
                    let mut all_flat = true;
                    let mut any_missing = false;
                    for &p in inc {
                        if !active_poly[p] {
                            all_flat = false;
                            break;
                        }
                        if dot3(poly_normals[p], cap_n) < 0.82 {
                            all_flat = false;
                            break;
                        }
                        if !pset.contains(&p) {
                            any_missing = true;
                        }
                    }
                    if all_flat && any_missing {
                        for &p in inc {
                            if active_poly[p] && pset.insert(p) {
                                polys.push(p);
                                added = true;
                            }
                        }
                    }
                }
                if !added {
                    break;
                }
            }
        };

        let mut base_cap: Vec<usize> = base_cap_set.into_iter().collect();
        base_cap.sort_unstable();
        close_flat_fan_poles(&mut base_cap);

        let eval_candidate = |cand_polys: &[usize]| -> Option<(f64, usize, Vec<usize>)> {
            if cand_polys.len() < 8 || cand_polys.len() * 3 > rem_count * 2 {
                return None;
            }
            let cand_set: HashSet<usize> = cand_polys.iter().copied().collect();
            // Verify connected
            let mut seen = HashSet::default();
            let mut q = VecDeque::new();
            seen.insert(cand_polys[0]);
            q.push_back(cand_polys[0]);
            while let Some(u) = q.pop_front() {
                for (nbr, _) in &poly_adj[u] {
                    if cand_set.contains(nbr) && seen.insert(*nbr) {
                        q.push_back(*nbr);
                    }
                }
            }
            if seen.len() != cand_polys.len() {
                return None;
            }

            // Collect rim edges and ensure candidate does not touch outer boundary vertices.
            let mut rim_edges: Vec<(usize, usize)> = Vec::new(); // (eid, outside_poly)
            let mut rim_adj: HashMap<usize, Vec<usize>> = HashMap::default();
            for &u in cand_polys {
                for &fid in &poly_tris[u] {
                    if mesh.faces[fid].iter().any(|v| outer_bnd_verts.contains(v)) {
                        return None;
                    }
                }
                for &(nbr, ref eids) in &poly_adj[u] {
                    if active_poly[nbr] && !cand_set.contains(&nbr) {
                        for &eid in eids {
                            if mesh.edges[eid].seam_cost_mult >= 20.0 {
                                return None;
                            }
                            rim_edges.push((eid, nbr));
                            let e = &mesh.edges[eid];
                            rim_adj.entry(e.vertex_a).or_default().push(e.vertex_b);
                            rim_adj.entry(e.vertex_b).or_default().push(e.vertex_a);
                        }
                    }
                }
            }
            if rim_edges.len() < 6 {
                return None;
            }
            if !rim_adj.values().all(|nbrs| nbrs.len() == 2) {
                return None;
            }
            // Verify single closed loop.
            let start_v = *rim_adj.keys().min()?;
            let mut loop_seen: HashSet<usize> = HashSet::default();
            let mut cur_v = start_v;
            let mut prev_v = usize::MAX;
            while loop_seen.insert(cur_v) {
                let nbrs = &rim_adj[&cur_v];
                let nxt = if nbrs[0] != prev_v { nbrs[0] } else { nbrs[1] };
                prev_v = cur_v;
                cur_v = nxt;
            }
            if loop_seen.len() != rim_adj.len() {
                return None;
            }

            let mut cand_n_sum = [0.0, 0.0, 0.0];
            for &u in cand_polys {
                cand_n_sum = add3(cand_n_sum, scale3(poly_normals[u], poly_areas[u]));
            }
            let cand_n = normalize3(cand_n_sum).0;

            // Per-rim-edge bevel check: forbid cutting flat coplanar edges and ensure >=95% of
            // rim edges transition >=50 deg away from `cand_n` within 1..3 outward hops.
            let mut edge_turned_ok = 0usize;
            for &(eid, out_poly) in &rim_edges {
                let edge_dih = mesh.edges[eid].signed_dihedral_deg.abs();
                let out_ang = dot3(poly_normals[out_poly], cand_n)
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                if edge_dih < 5.0 && out_ang < 25.0 {
                    return None;
                }

                let mut max_turn = out_ang;
                let mut local_seen: HashSet<usize> = HashSet::default();
                let mut local_q = VecDeque::new();
                local_seen.insert(out_poly);
                local_q.push_back((out_poly, 1usize));
                while let Some((p, hop)) = local_q.pop_front() {
                    if hop >= 3 {
                        continue;
                    }
                    for &(nbr, _) in &poly_adj[p] {
                        if active_poly[nbr] && !cand_set.contains(&nbr) && local_seen.insert(nbr) {
                            let ang = dot3(poly_normals[nbr], cand_n)
                                .clamp(-1.0, 1.0)
                                .acos()
                                .to_degrees();
                            max_turn = max_turn.max(ang);
                            local_q.push_back((nbr, hop + 1));
                        }
                    }
                }
                if max_turn >= 50.0 {
                    edge_turned_ok += 1;
                }
            }
            if edge_turned_ok * 20 < rim_edges.len() * 19 {
                return None;
            }

            // Global 2..3-ring outward normal verification.
            let mut dist: HashMap<usize, usize> = HashMap::default();
            let mut bfs_q = VecDeque::new();
            for &u in cand_polys {
                dist.insert(u, 0);
                let on_rim = poly_adj[u]
                    .iter()
                    .any(|(nbr, _)| active_poly[*nbr] && !cand_set.contains(nbr));
                if on_rim {
                    bfs_q.push_back(u);
                }
            }
            let mut ring2 = Vec::new();
            let mut ring3 = Vec::new();
            while let Some(u) = bfs_q.pop_front() {
                let d = dist[&u];
                if d >= 3 {
                    continue;
                }
                for (nbr, _) in &poly_adj[u] {
                    if active_poly[*nbr] && !dist.contains_key(nbr) {
                        let nd = d + 1;
                        dist.insert(*nbr, nd);
                        let ang = dot3(poly_normals[*nbr], cand_n).clamp(-1.0, 1.0).acos().to_degrees();
                        if nd == 2 {
                            ring2.push(ang);
                        } else if nd == 3 {
                            ring3.push(ang);
                        }
                        bfs_q.push_back(*nbr);
                    }
                }
            }
            let cap_deg = bevel_cap_deg.clamp(15.0, 90.0);
            let ring2_thresh = (cap_deg - 5.0).max(15.0);
            let check_ring = |angs: &[f64], thresh_deg: f64| -> bool {
                if angs.is_empty() {
                    return false;
                }
                let high = angs.iter().filter(|&&a| a >= thresh_deg).count();
                let mean = angs.iter().sum::<f64>() / angs.len() as f64;
                high * 4 >= angs.len() * 3 && mean >= cap_deg
            };
            if !(check_ring(&ring2, ring2_thresh) || check_ring(&ring3, cap_deg)) {
                return None;
            }

            let mut len_sum = 0.0f64;
            let mut dih_sum = 0.0f64;
            for &(eid, _) in &rim_edges {
                let e = &mesh.edges[eid];
                let elen = e.length.max(1e-8);
                len_sum += elen;
                dih_sum += elen * e.signed_dihedral_deg.abs();
            }
            let mean_rim_dih = dih_sum / len_sum.max(1e-12);
            Some((mean_rim_dih, cand_polys.len(), cand_polys.to_vec()))
        };

        let mut candidates: Vec<(f64, usize, Vec<usize>)> = Vec::new();
        if let Some(c0) = eval_candidate(&base_cap) {
            candidates.push(c0);
        }

        // Peel 1-2 tilted bevel rings (`dot(n, cap_n) < 0.96`), keeping flat poles closed.
        let mut peeled = base_cap.clone();
        for _step in 0..2 {
            let pset: HashSet<usize> = peeled.iter().copied().collect();
            let mut next_peeled: Vec<usize> = peeled
                .iter()
                .copied()
                .filter(|&u| {
                    let on_rim = poly_adj[u]
                        .iter()
                        .any(|(nbr, _)| active_poly[*nbr] && !pset.contains(nbr));
                    !(on_rim && dot3(poly_normals[u], cap_n) < 0.96)
                })
                .collect();
            close_flat_fan_poles(&mut next_peeled);
            if next_peeled.len() == peeled.len() {
                break;
            }
            peeled = next_peeled;
            if let Some(cp) = eval_candidate(&peeled) {
                candidates.push(cp);
            }
        }

        // Grow 1 ring outward (`dot(n, cap_n) > 0.35`).
        let bset: HashSet<usize> = base_cap.iter().copied().collect();
        let mut grown = base_cap;
        let mut grown_set = bset.clone();
        for &u in &bset {
            for (nbr, _) in &poly_adj[u] {
                if active_poly[*nbr]
                    && !grown_set.contains(nbr)
                    && dot3(poly_normals[*nbr], cap_n) > 0.35
                {
                    grown_set.insert(*nbr);
                    grown.push(*nbr);
                }
            }
        }
        close_flat_fan_poles(&mut grown);
        if grown.len() > bset.len() {
            if let Some(cg) = eval_candidate(&grown) {
                candidates.push(cg);
            }
        }

        candidates.sort_by(|a, b| {
            // Prefer highest rim dihedral; within 0.5 deg prefer the smaller/flatter cap.
            if (b.0 - a.0).abs() > 0.5 {
                b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)
            } else {
                a.1.cmp(&b.1)
            }
        });

        let Some((_, _, chosen_cap)) = candidates.into_iter().next() else {
            continue;
        };

        let mut cap_faces = Vec::new();
        for &u in &chosen_cap {
            active_poly[u] = false;
            cap_faces.extend_from_slice(&poly_tris[u]);
        }
        out_groups.push(cap_faces);
        caps_split += 1;
    }

    if caps_split == 0 {
        return (vec![comp_faces.to_vec()], 0);
    }

    // Collect remaining active polygons by connected component.
    let mut rem_seen = vec![false; poly_count];
    for start in 0..poly_count {
        if !active_poly[start] || rem_seen[start] {
            continue;
        }
        let mut q = VecDeque::new();
        rem_seen[start] = true;
        q.push_back(start);
        let mut group_faces = Vec::new();
        while let Some(u) = q.pop_front() {
            group_faces.extend_from_slice(&poly_tris[u]);
            for (nbr, _) in &poly_adj[u] {
                if active_poly[*nbr] && !rem_seen[*nbr] {
                    rem_seen[*nbr] = true;
                    q.push_back(*nbr);
                }
            }
        }
        if !group_faces.is_empty() {
            out_groups.push(group_faces);
        }
    }

    (out_groups, caps_split)
}

/// Measures average 3D turning angle (degrees) and fraction of sharp turns (> 45 deg)
/// at degree-2 inter-chart seam vertices.
pub fn measure_seam_jaggedness(mesh: &PreparedMesh, face_chart: &[usize]) -> (usize, f64, f64) {
    let vert_count = mesh.positions.len();
    let mut vert_seam_neighbors: Vec<Vec<(usize, (usize, usize))>> = vec![Vec::new(); vert_count];

    for edge in &mesh.edges {
        if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold {
            continue;
        }
        let Some((f0, f1)) = edge.face_pair else {
            continue;
        };
        let c0 = face_chart[f0];
        let c1 = face_chart[f1];
        if c0 == usize::MAX || c1 == usize::MAX || c0 == c1 {
            continue;
        }
        let pair = if c0 < c1 { (c0, c1) } else { (c1, c0) };
        vert_seam_neighbors[edge.vertex_a].push((edge.vertex_b, pair));
        vert_seam_neighbors[edge.vertex_b].push((edge.vertex_a, pair));
    }

    let mut count = 0usize;
    let mut turn_sum = 0.0f64;
    let mut sharp_count = 0usize;
    for (v, nbrs) in vert_seam_neighbors.iter().enumerate() {
        if nbrs.len() != 2 || nbrs[0].1 != nbrs[1].1 {
            continue;
        }
        let (d1, l1) = normalize3(sub3(mesh.positions[v], mesh.positions[nbrs[0].0]));
        let (d2, l2) = normalize3(sub3(mesh.positions[nbrs[1].0], mesh.positions[v]));
        if l1 <= 1e-12 || l2 <= 1e-12 {
            continue;
        }
        let turn_deg = dot3(d1, d2).clamp(-1.0, 1.0).acos().to_degrees();
        count += 1;
        turn_sum += turn_deg;
        if turn_deg > 45.0 {
            sharp_count += 1;
        }
    }

    if count == 0 {
        (0, 0.0, 0.0)
    } else {
        (count, turn_sum / count as f64, 100.0 * sharp_count as f64 / count as f64)
    }
}

/// Straightens jagged inter-chart seams by rerouting junction-to-junction seam chains
/// along edge loops using turn-angle-penalized Dijkstra within a local band, strictly
/// preserving quad/n-gon diagonals (`is_locked_interior`) and forced seams.
pub fn straighten_chart_seams(
    mesh: &PreparedMesh,
    face_chart: &mut [usize],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> (usize, HashSet<usize>) {
    straighten_chart_seams_with_organic(mesh, face_chart, cut_costs, config, None)
}

pub(crate) fn straighten_chart_seams_with_organic(
    mesh: &PreparedMesh,
    face_chart: &mut [usize],
    cut_costs: &[f64],
    config: &UnwrapConfig,
    organic_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
) -> (usize, HashSet<usize>) {
    let hard_crease_opt = if config.organic_mode {
        None
    } else {
        Some(config.hard_crease_deg)
    };
    const BAND_HOPS: usize = 6;
    const TURN_WEIGHT: f64 = 4.0;
    const MIN_IMPROVEMENT: f64 = 0.96;

    let vert_count = mesh.positions.len();
    let face_count = mesh.faces.len();
    if vert_count == 0 || face_count == 0 {
        return (0, HashSet::default());
    }

    let mut vert_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); vert_count];
    let mut is_mesh_bnd_vert = vec![false; vert_count];
    let mut is_forced_seam_vert = vec![false; vert_count];
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_boundary || edge.is_non_manifold {
            is_mesh_bnd_vert[edge.vertex_a] = true;
            is_mesh_bnd_vert[edge.vertex_b] = true;
        }
        if edge.is_forced_seam {
            is_forced_seam_vert[edge.vertex_a] = true;
            is_forced_seam_vert[edge.vertex_b] = true;
        }
        if !edge.is_locked_interior {
            vert_edges[edge.vertex_a].push((edge.vertex_b, eid));
            vert_edges[edge.vertex_b].push((edge.vertex_a, eid));
        }
    }

    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for (fid, tri) in mesh.faces.iter().enumerate() {
        for &v in tri {
            vert_faces[v].push(fid);
        }
    }

    let x_plane_eps = if config.symmetry_x && !mesh.original_positions.is_empty() {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        for p in &mesh.original_positions {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
        }
        ((max_x - min_x).max(0.0) * 1e-3).max(1e-5)
    } else {
        -1.0
    };
    let on_x_plane = |v: usize| -> bool {
        if x_plane_eps <= 0.0 {
            return false;
        }
        let orig_v = mesh.manifold_to_original.get(v).copied().unwrap_or(v);
        mesh.original_positions
            .get(orig_v)
            .is_some_and(|p| p[0].abs() <= x_plane_eps)
    };

    let edge_base_cost = |eid: usize| -> f64 {
        let edge = &mesh.edges[eid];
        let elen = edge.length.max(1e-8);
        let abs_dih = edge.signed_dihedral_deg.abs();
        let crease_mult = if abs_dih >= config.hard_crease_deg {
            0.22
        } else if abs_dih >= 22.0 || edge.signed_dihedral_deg <= -12.0 {
            0.50
        } else {
            1.0
        };
        let vis_norm = (cut_costs[eid] / elen).clamp(0.05, 1.5);
        let sym_mult = if organic_ctx.is_some_and(|(_, sym)| sym.active && sym.is_midline_edge[eid])
            || (config.symmetry_x && on_x_plane(edge.vertex_a) && on_x_plane(edge.vertex_b))
        {
            0.35
        } else {
            1.0
        };
        elen * (0.85 * crease_mult + 0.15 * vis_norm) * sym_mult * edge.seam_cost_mult
    };

    let mut total_chains_fixed = 0usize;
    let mut modified_charts: HashSet<usize> = HashSet::default();

    for _outer_pass in 0..2 {
        let mut seam_edges: Vec<usize> = Vec::new();
        let mut vert_seam_edges: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
        for (eid, edge) in mesh.edges.iter().enumerate() {
            if edge.is_locked_interior || edge.is_boundary || edge.is_non_manifold {
                continue;
            }
            let Some((f0, f1)) = edge.face_pair else {
                continue;
            };
            let c0 = face_chart[f0];
            let c1 = face_chart[f1];
            if c0 != usize::MAX && c1 != usize::MAX && c0 != c1 {
                seam_edges.push(eid);
                vert_seam_edges[edge.vertex_a].push(eid);
                vert_seam_edges[edge.vertex_b].push(eid);
            }
        }
        if seam_edges.is_empty() {
            break;
        }

        let mut is_junction = vec![false; vert_count];
        for v in 0..vert_count {
            if vert_seam_edges[v].is_empty() {
                continue;
            }
            if is_mesh_bnd_vert[v] || is_forced_seam_vert[v] || vert_seam_edges[v].len() != 2 {
                is_junction[v] = true;
                continue;
            }
            let mut distinct_charts: Vec<usize> = Vec::with_capacity(4);
            for &fid in &vert_faces[v] {
                let c = face_chart[fid];
                if c != usize::MAX && !distinct_charts.contains(&c) {
                    distinct_charts.push(c);
                    if distinct_charts.len() >= 3 {
                        is_junction[v] = true;
                        break;
                    }
                }
            }
        }

        let mut used_seam_edge: HashSet<usize> = HashSet::with_capacity_and_hasher(seam_edges.len(), Default::default());
        struct SeamChain {
            chart_a: usize,
            chart_b: usize,
            verts: Vec<usize>,
            edges: Vec<usize>,
        }
        let mut chains: Vec<SeamChain> = Vec::new();

        // 1. Open junction-to-junction chains
        for start_v in 0..vert_count {
            if !is_junction[start_v] || vert_seam_edges[start_v].is_empty() {
                continue;
            }
            for &first_eid in &vert_seam_edges[start_v] {
                if used_seam_edge.contains(&first_eid) {
                    continue;
                }
                let first_edge = &mesh.edges[first_eid];
                let Some((f0, f1)) = first_edge.face_pair else {
                    continue;
                };
                let (ca, cb) = {
                    let c0 = face_chart[f0];
                    let c1 = face_chart[f1];
                    if c0 < c1 { (c0, c1) } else { (c1, c0) }
                };

                let mut verts = vec![start_v];
                let mut edges = vec![first_eid];
                used_seam_edge.insert(first_eid);
                let mut cur_v = if first_edge.vertex_a == start_v {
                    first_edge.vertex_b
                } else {
                    first_edge.vertex_a
                };
                verts.push(cur_v);

                while !is_junction[cur_v] {
                    let mut next_opt: Option<(usize, usize)> = None;
                    for &cand_eid in &vert_seam_edges[cur_v] {
                        if used_seam_edge.contains(&cand_eid) {
                            continue;
                        }
                        let ce = &mesh.edges[cand_eid];
                        let Some((cf0, cf1)) = ce.face_pair else {
                            continue;
                        };
                        let (cca, ccb) = {
                            let c0 = face_chart[cf0];
                            let c1 = face_chart[cf1];
                            if c0 < c1 { (c0, c1) } else { (c1, c0) }
                        };
                        if cca == ca && ccb == cb {
                            let nxt = if ce.vertex_a == cur_v { ce.vertex_b } else { ce.vertex_a };
                            next_opt = Some((cand_eid, nxt));
                            break;
                        }
                    }
                    let Some((next_eid, next_v)) = next_opt else {
                        break;
                    };
                    used_seam_edge.insert(next_eid);
                    edges.push(next_eid);
                    verts.push(next_v);
                    cur_v = next_v;
                }

                if edges.len() >= 2 && verts[0] != *verts.last().unwrap() {
                    chains.push(SeamChain {
                        chart_a: ca,
                        chart_b: cb,
                        verts,
                        edges,
                    });
                }
            }
        }

        // 2. Closed degree-2 seam loops: split into two half-chains pinned at antipodes.
        for &seed_eid in &seam_edges {
            if used_seam_edge.contains(&seed_eid) {
                continue;
            }
            let seed_edge = &mesh.edges[seed_eid];
            let Some((f0, f1)) = seed_edge.face_pair else {
                continue;
            };
            let (ca, cb) = {
                let c0 = face_chart[f0];
                let c1 = face_chart[f1];
                if c0 < c1 { (c0, c1) } else { (c1, c0) }
            };
            let start_v = seed_edge.vertex_a;
            let mut loop_verts = vec![start_v];
            let mut loop_edges = vec![seed_eid];
            used_seam_edge.insert(seed_eid);
            let mut cur_v = seed_edge.vertex_b;
            while cur_v != start_v {
                loop_verts.push(cur_v);
                let mut next_opt: Option<(usize, usize)> = None;
                for &cand_eid in &vert_seam_edges[cur_v] {
                    if !used_seam_edge.contains(&cand_eid) {
                        let ce = &mesh.edges[cand_eid];
                        let nxt = if ce.vertex_a == cur_v { ce.vertex_b } else { ce.vertex_a };
                        next_opt = Some((cand_eid, nxt));
                        break;
                    }
                }
                let Some((next_eid, next_v)) = next_opt else {
                    break;
                };
                used_seam_edge.insert(next_eid);
                loop_edges.push(next_eid);
                cur_v = next_v;
            }
            if cur_v == start_v && loop_edges.len() >= 6 {
                let n_loop = loop_verts.len();
                let mut loop_max_turn = 0.0f64;
                let mut loop_has_v4_turn = false;
                for i in 0..n_loop {
                    let va = loop_verts[(i + n_loop - 1) % n_loop];
                    let vb = loop_verts[i];
                    let vc = loop_verts[(i + 1) % n_loop];
                    let (d1, l1) = normalize3(sub3(mesh.positions[vb], mesh.positions[va]));
                    let (d2, l2) = normalize3(sub3(mesh.positions[vc], mesh.positions[vb]));
                    if l1 > 1e-12 && l2 > 1e-12 {
                        let turn_deg = dot3(d1, d2).clamp(-1.0, 1.0).acos().to_degrees();
                        loop_max_turn = loop_max_turn.max(turn_deg);
                    }
                    if let Some((qg, _)) = organic_ctx {
                        let pe = loop_edges[(i + n_loop - 1) % n_loop];
                        let ne = loop_edges[i];
                        let near_feature = hard_crease_opt.is_some_and(|cdeg| {
                            let ft = cdeg * 0.80;
                            mesh.edges[pe].signed_dihedral_deg.abs() >= ft
                                || mesh.edges[ne].signed_dihedral_deg.abs() >= ft
                        });
                        if !near_feature && qg.is_v4_quad[vb] && qg.opposite_edge(vb, pe) != Some(ne)
                        {
                            loop_has_v4_turn = true;
                        }
                    }
                }
                if loop_max_turn < 35.0 && !loop_has_v4_turn {
                    continue;
                }
                let mid = loop_edges.len() / 2;
                let mut v1 = loop_verts[0..=mid].to_vec();
                let e1 = loop_edges[0..mid].to_vec();
                let mut v2 = loop_verts[mid..].to_vec();
                v2.push(start_v);
                let e2 = loop_edges[mid..].to_vec();
                if e1.len() >= 2 && v1[0] != *v1.last().unwrap() {
                    chains.push(SeamChain {
                        chart_a: ca,
                        chart_b: cb,
                        verts: std::mem::take(&mut v1),
                        edges: e1,
                    });
                }
                if e2.len() >= 2 && v2[0] != *v2.last().unwrap() {
                    chains.push(SeamChain {
                        chart_a: ca,
                        chart_b: cb,
                        verts: v2,
                        edges: e2,
                    });
                }
            }
        }

        let mut pass_fixed = 0usize;
        for chain in chains {
            let chart_a = chain.chart_a;
            let chart_b = chain.chart_b;
            if chain.edges.len() < 2 {
                continue;
            }
            let v_start = chain.verts[0];
            let v_end = *chain.verts.last().unwrap();
            if v_start == v_end {
                continue;
            }

            // Re-verify chain still separates (chart_a, chart_b) and contains no forced seam.
            let chain_still_valid = chain.edges.iter().all(|&eid| {
                let edge = &mesh.edges[eid];
                if edge.is_forced_seam || edge.is_locked_interior {
                    return false;
                }
                let Some((f0, f1)) = edge.face_pair else {
                    return false;
                };
                let c0 = face_chart[f0];
                let c1 = face_chart[f1];
                (c0 == chart_a && c1 == chart_b) || (c0 == chart_b && c1 == chart_a)
            });
            if !chain_still_valid {
                continue;
            }

            if !config.organic_mode && organic_ctx.is_some() {
                let crease_thresh = config.hard_crease_deg * 0.85;
                let mut total_len = 0.0f64;
                let mut sharp_len = 0.0f64;
                for &eid in &chain.edges {
                    let e = &mesh.edges[eid];
                    total_len += e.length;
                    if e.signed_dihedral_deg.abs() >= crease_thresh {
                        sharp_len += e.length;
                    }
                }
                if total_len > 1e-12 && sharp_len >= 0.75 * total_len {
                    continue;
                }
            }

            let mut max_turn_deg = 0.0f64;
            let mut has_v4_turn = false;
            for idx in 1..chain.verts.len().saturating_sub(1) {
                let va = chain.verts[idx - 1];
                let vb = chain.verts[idx];
                let vc = chain.verts[idx + 1];
                let (d1, l1) = normalize3(sub3(mesh.positions[vb], mesh.positions[va]));
                let (d2, l2) = normalize3(sub3(mesh.positions[vc], mesh.positions[vb]));
                if l1 > 1e-12 && l2 > 1e-12 {
                    let turn_deg = dot3(d1, d2).clamp(-1.0, 1.0).acos().to_degrees();
                    max_turn_deg = max_turn_deg.max(turn_deg);
                }
                if let Some((qg, _)) = organic_ctx {
                    let pe = chain.edges[idx - 1];
                    let ne = chain.edges[idx];
                    let near_feature = hard_crease_opt.is_some_and(|cdeg| {
                        let ft = cdeg * 0.80;
                        mesh.edges[pe].signed_dihedral_deg.abs() >= ft
                            || mesh.edges[ne].signed_dihedral_deg.abs() >= ft
                    });
                    if !near_feature && qg.is_v4_quad[vb] && qg.opposite_edge(vb, pe) != Some(ne) {
                        has_v4_turn = true;
                    }
                }
            }
            if max_turn_deg < 35.0 && !has_v4_turn {
                continue;
            }

            let chain_edge_set: HashSet<usize> = chain.edges.iter().copied().collect();

            // Original chain cost under the turn-penalized (or quad-loop-aware) objective.
            let mut orig_cost = 0.0f64;
            for (idx, &eid) in chain.edges.iter().enumerate() {
                if idx == 0 {
                    orig_cost += edge_base_cost(eid);
                } else {
                    let prev_eid = chain.edges[idx - 1];
                    let va = chain.verts[idx - 1];
                    let vb = chain.verts[idx];
                    let vc = chain.verts[idx + 1];
                    let (d1, l1) = normalize3(sub3(mesh.positions[vb], mesh.positions[va]));
                    let (d2, l2) = normalize3(sub3(mesh.positions[vc], mesh.positions[vb]));
                    if let Some((qg, _)) = organic_ctx {
                        if l1 > 1e-12 && l2 > 1e-12 {
                            orig_cost += qg.transition_cost_with_crease_guard(
                                mesh,
                                vb,
                                prev_eid,
                                eid,
                                d1,
                                d2,
                                edge_base_cost(eid),
                                hard_crease_opt,
                            );
                        } else {
                            orig_cost += edge_base_cost(eid);
                        }
                    } else {
                        orig_cost += edge_base_cost(eid);
                        if l1 > 1e-12 && l2 > 1e-12 {
                            let turn = (1.0 - dot3(d1, d2)).clamp(0.0, 2.0);
                            let step_len =
                                0.5 * (mesh.edges[prev_eid].length + mesh.edges[eid].length).max(1e-8);
                            orig_cost += TURN_WEIGHT * step_len * turn;
                        }
                    }
                }
            }

            let vert_only_in_ab_and_clean = |v: usize| -> bool {
                if v == v_start || v == v_end {
                    return true;
                }
                if is_mesh_bnd_vert[v] || is_forced_seam_vert[v] {
                    return false;
                }
                for &fid in &vert_faces[v] {
                    let c = face_chart[fid];
                    if c != chart_a && c != chart_b {
                        return false;
                    }
                }
                for &(_, eid) in &vert_edges[v] {
                    if !chain_edge_set.contains(&eid) {
                        if let Some((f0, f1)) = mesh.edges[eid].face_pair {
                            if face_chart[f0] != face_chart[f1] {
                                return false;
                            }
                        }
                    }
                }
                true
            };

            // BFS local band of vertices within BAND_HOPS of the original chain.
            let mut band_map: HashMap<usize, usize> = HashMap::default();
            let mut band_verts: Vec<usize> = Vec::new();
            let mut band_queue: VecDeque<(usize, usize)> = VecDeque::new();
            for &cv in &chain.verts {
                if vert_only_in_ab_and_clean(cv) && !band_map.contains_key(&cv) {
                    let local = band_verts.len();
                    band_map.insert(cv, local);
                    band_verts.push(cv);
                    band_queue.push_back((cv, 0));
                }
            }
            while let Some((u, hops)) = band_queue.pop_front() {
                if hops >= BAND_HOPS {
                    continue;
                }
                for &(w, eid) in &vert_edges[u] {
                    let edge = &mesh.edges[eid];
                    if edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
                        continue;
                    }
                    let Some((f0, f1)) = edge.face_pair else {
                        continue;
                    };
                    let c0 = face_chart[f0];
                    let c1 = face_chart[f1];
                    if (c0 != chart_a && c0 != chart_b) || (c1 != chart_a && c1 != chart_b) {
                        continue;
                    }
                    if !band_map.contains_key(&w) && vert_only_in_ab_and_clean(w) {
                        let local = band_verts.len();
                        band_map.insert(w, local);
                        band_verts.push(w);
                        band_queue.push_back((w, hops + 1));
                    }
                }
            }

            let Some(&local_start) = band_map.get(&v_start) else {
                continue;
            };
            let Some(&local_end) = band_map.get(&v_end) else {
                continue;
            };

            // Build directed band edges for turn-aware state-space Dijkstra.
            let mut dir_edges: Vec<(usize, usize, usize)> = Vec::new();
            let mut out_dirs: Vec<Vec<usize>> = vec![Vec::new(); band_verts.len()];
            for (lu, &gu) in band_verts.iter().enumerate() {
                for &(gw, eid) in &vert_edges[gu] {
                    let Some(&lw) = band_map.get(&gw) else {
                        continue;
                    };
                    let edge = &mesh.edges[eid];
                    if edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
                        continue;
                    }
                    let Some((f0, f1)) = edge.face_pair else {
                        continue;
                    };
                    let c0 = face_chart[f0];
                    let c1 = face_chart[f1];
                    if (c0 != chart_a && c0 != chart_b) || (c1 != chart_a && c1 != chart_b) {
                        continue;
                    }
                    let dir_idx = dir_edges.len();
                    dir_edges.push((lu, lw, eid));
                    out_dirs[lu].push(dir_idx);
                }
            }

            if dir_edges.is_empty() {
                continue;
            }

            let mut dist = vec![f64::INFINITY; dir_edges.len()];
            let mut prev_dir = vec![usize::MAX; dir_edges.len()];
            let mut heap = BinaryHeap::new();
            for &d_idx in &out_dirs[local_start] {
                let (_, lw, eid) = dir_edges[d_idx];
                if lw == local_start {
                    continue;
                }
                let c0 = edge_base_cost(eid);
                if c0 < dist[d_idx] {
                    dist[d_idx] = c0;
                    heap.push(HeapItem { cost: c0, vertex: d_idx });
                }
            }

            let mut best_end_dir: Option<(usize, f64)> = None;
            while let Some(HeapItem { cost, vertex: d_idx }) = heap.pop() {
                if cost > dist[d_idx] {
                    continue;
                }
                let (prev_lu, lu, prev_eid) = dir_edges[d_idx];
                if lu == local_end {
                    best_end_dir = Some((d_idx, cost));
                    break;
                }
                if cost >= orig_cost * MIN_IMPROVEMENT {
                    continue;
                }
                let prev_gv = band_verts[prev_lu];
                let cur_gv = band_verts[lu];
                let (dir_prev, len_prev) =
                    normalize3(sub3(mesh.positions[cur_gv], mesh.positions[prev_gv]));
                if len_prev <= 1e-12 {
                    continue;
                }

                for &next_d in &out_dirs[lu] {
                    let (_, lw, next_eid) = dir_edges[next_d];
                    if lw == prev_lu || next_eid == prev_eid || lw == local_start {
                        continue;
                    }
                    let nxt_gv = band_verts[lw];
                    let (dir_next, len_next) =
                        normalize3(sub3(mesh.positions[nxt_gv], mesh.positions[cur_gv]));
                    if len_next <= 1e-12 {
                        continue;
                    }
                    let next_cost = if let Some((qg, _)) = organic_ctx {
                        cost + qg.transition_cost_with_crease_guard(
                            mesh,
                            cur_gv,
                            prev_eid,
                            next_eid,
                            dir_prev,
                            dir_next,
                            edge_base_cost(next_eid),
                            hard_crease_opt,
                        )
                    } else {
                        let turn = (1.0 - dot3(dir_prev, dir_next)).clamp(0.0, 2.0);
                        let step_len =
                            0.5 * (mesh.edges[prev_eid].length + mesh.edges[next_eid].length).max(1e-8);
                        cost + edge_base_cost(next_eid) + TURN_WEIGHT * step_len * turn
                    };
                    if next_cost < dist[next_d] && next_cost < orig_cost * MIN_IMPROVEMENT {
                        dist[next_d] = next_cost;
                        prev_dir[next_d] = d_idx;
                        heap.push(HeapItem {
                            cost: next_cost,
                            vertex: next_d,
                        });
                    }
                }
            }

            let Some((end_d, new_cost)) = best_end_dir else {
                continue;
            };
            if !(new_cost < orig_cost * MIN_IMPROVEMENT) {
                continue;
            }

            let mut new_path_dirs: Vec<usize> = Vec::new();
            let mut new_path_edges: Vec<usize> = Vec::new();
            let mut cur_d = end_d;
            while cur_d != usize::MAX {
                new_path_dirs.push(cur_d);
                new_path_edges.push(dir_edges[cur_d].2);
                cur_d = prev_dir[cur_d];
            }
            new_path_dirs.reverse();
            new_path_edges.reverse();
            if new_path_edges == chain.edges {
                continue;
            }
            if !config.organic_mode {
                if let (Some((qg, _)), Some(cdeg)) = (organic_ctx, hard_crease_opt) {
                    let feat_thresh = cdeg * 0.85;
                    let mut orig_v4_turns = 0usize;
                    for idx in 1..chain.edges.len() {
                        let vb = chain.verts[idx];
                        let pe = chain.edges[idx - 1];
                        let ne = chain.edges[idx];
                        if mesh.edges[pe].signed_dihedral_deg.abs() < feat_thresh
                            && mesh.edges[ne].signed_dihedral_deg.abs() < feat_thresh
                            && qg.is_v4_quad[vb]
                            && qg.opposite_edge(vb, pe) != Some(ne)
                        {
                            orig_v4_turns += 1;
                        }
                    }
                    let mut new_v4_turns = 0usize;
                    for idx in 1..new_path_dirs.len() {
                        let vb = band_verts[dir_edges[new_path_dirs[idx]].0];
                        let pe = dir_edges[new_path_dirs[idx - 1]].2;
                        let ne = dir_edges[new_path_dirs[idx]].2;
                        if mesh.edges[pe].signed_dihedral_deg.abs() < feat_thresh
                            && mesh.edges[ne].signed_dihedral_deg.abs() < feat_thresh
                            && qg.is_v4_quad[vb]
                            && qg.opposite_edge(vb, pe) != Some(ne)
                        {
                            new_v4_turns += 1;
                        }
                    }
                    if new_v4_turns > orig_v4_turns {
                        continue;
                    }
                }
            }

            // Re-partition chart_a U chart_b via flood-fill across non-cut edges.
            let mut region_faces: Vec<usize> = Vec::new();
            for (fid, &cid) in face_chart.iter().enumerate() {
                if cid == chart_a || cid == chart_b {
                    region_faces.push(fid);
                }
            }
            let mut cut_set: HashSet<usize> = HashSet::default();
            for &fid in &region_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[fid][corner];
                    if chain_edge_set.contains(&eid) {
                        continue;
                    }
                    if let Some(nbr) = mesh.face_neighbors[fid][corner] {
                        let nc = face_chart[nbr];
                        if (nc == chart_a || nc == chart_b) && nc != face_chart[fid] {
                            cut_set.insert(eid);
                        }
                    }
                }
            }
            for &eid in &new_path_edges {
                cut_set.insert(eid);
            }

            let mut comps: Vec<Vec<usize>> = Vec::new();
            let mut seen_region: HashSet<usize> =
                HashSet::with_capacity_and_hasher(region_faces.len(), Default::default());
            let mut queue = VecDeque::new();
            for &seed in &region_faces {
                if seen_region.contains(&seed) {
                    continue;
                }
                let mut comp = Vec::new();
                seen_region.insert(seed);
                queue.push_back(seed);
                while let Some(fid) = queue.pop_front() {
                    comp.push(fid);
                    for corner in 0..3 {
                        let eid = mesh.face_edge_indices[fid][corner];
                        if cut_set.contains(&eid) {
                            continue;
                        }
                        if let Some(nbr) = mesh.face_neighbors[fid][corner] {
                            let nc = face_chart[nbr];
                            if (nc == chart_a || nc == chart_b) && !seen_region.contains(&nbr) {
                                seen_region.insert(nbr);
                                queue.push_back(nbr);
                            }
                        }
                    }
                }
                comps.push(comp);
            }

            if comps.len() != 2 || comps[0].is_empty() || comps[1].is_empty() {
                continue;
            }

            // Verify no polygon face_group is split across the two components.
            let comp0_polys: HashSet<u32> = comps[0].iter().map(|&f| mesh.face_groups[f]).collect();
            let poly_split = comps[1]
                .iter()
                .any(|&f| comp0_polys.contains(&mesh.face_groups[f]));
            if poly_split {
                continue;
            }

            let c0_in_a = comps[0].iter().filter(|&&f| face_chart[f] == chart_a).count();
            let c0_in_b = comps[0].len() - c0_in_a;
            let c1_in_a = comps[1].iter().filter(|&&f| face_chart[f] == chart_a).count();
            let c1_in_b = comps[1].len() - c1_in_a;

            let (assign_0, assign_1) = if c0_in_a + c1_in_b >= c0_in_b + c1_in_a {
                (chart_a, chart_b)
            } else {
                (chart_b, chart_a)
            };

            for &f in &comps[0] {
                face_chart[f] = assign_0;
            }
            for &f in &comps[1] {
                face_chart[f] = assign_1;
            }

            modified_charts.insert(chart_a);
            modified_charts.insert(chart_b);
            pass_fixed += 1;
            total_chains_fixed += 1;
        }

        if pass_fixed == 0 {
            break;
        }
    }

    (total_chains_fixed, modified_charts)
}

fn split_by_normal_cone(
    mesh: &PreparedMesh,
    group: &[usize],
    min_cos: f64,
    hard_crease_deg: f64,
    smoothed_normals: &[[f64; 3]],
    is_interior_manifold: &[bool],
) -> Vec<Vec<usize>> {
    let group_set: HashSet<usize> = group.iter().copied().collect();
    let mut visited: HashSet<usize> = HashSet::with_capacity_and_hasher(group.len(), Default::default());
    let mut ordered = group.to_vec();
    ordered.sort_by(|&a_id, &b_id| {
        mesh.face_areas[b_id]
            .partial_cmp(&mesh.face_areas[a_id])
            .unwrap_or(Ordering::Equal)
    });

    let mut result = Vec::new();
    for seed in ordered {
        if visited.contains(&seed) {
            continue;
        }
        let seed_normal = smoothed_normals[seed];
        let mut sub = Vec::new();
        let mut queue = VecDeque::new();
        visited.insert(seed);
        queue.push_back(seed);
        while let Some(face_id) = queue.pop_front() {
            sub.push(face_id);
            for corner in 0..3 {
                let edge_id = mesh.face_edge_indices[face_id][corner];
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    let is_locked = mesh.edges[edge_id].is_locked_interior;
                    if !is_locked
                        && (mesh.edges[edge_id].is_forced_seam
                            || effective_crease_deg(
                                mesh,
                                smoothed_normals,
                                is_interior_manifold,
                                face_id,
                                neighbor,
                                edge_id,
                            ) >= hard_crease_deg)
                    {
                        continue;
                    }
                    if group_set.contains(&neighbor)
                        && !visited.contains(&neighbor)
                        && (is_locked || dot3(smoothed_normals[neighbor], seed_normal) >= min_cos)
                    {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        result.push(sub);
    }
    result
}

pub fn cut_group_to_disks(
    mesh: &PreparedMesh,
    group_faces: &[usize],
    cut_costs: &[f64],
    depth: usize,
) -> Vec<ChartDisk> {
    let empty_seeds = HashSet::default();
    cut_group_to_disks_with_seed_cuts(mesh, group_faces, cut_costs, &empty_seeds, depth)
}

pub(crate) fn cut_group_to_disks_with_seed_cuts(
    mesh: &PreparedMesh,
    group_faces: &[usize],
    cut_costs: &[f64],
    seed_cuts: &HashSet<usize>,
    depth: usize,
) -> Vec<ChartDisk> {
    cut_group_to_disks_with_quad_loops(mesh, group_faces, cut_costs, seed_cuts, depth, None, None)
}

pub(crate) fn cut_group_to_disks_with_quad_loops(
    mesh: &PreparedMesh,
    group_faces: &[usize],
    cut_costs: &[f64],
    seed_cuts: &HashSet<usize>,
    depth: usize,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> Vec<ChartDisk> {
    if group_faces.is_empty() {
        return Vec::new();
    }
    let group_set: HashSet<usize> = group_faces.iter().copied().collect();
    let mut seen: HashSet<usize> = HashSet::with_capacity_and_hasher(group_faces.len(), Default::default());
    let mut components: Vec<Vec<usize>> = Vec::new();

    for &seed in group_faces {
        if seen.contains(&seed) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        seen.insert(seed);
        queue.push_back(seed);
        while let Some(face_id) = queue.pop_front() {
            comp.push(face_id);
            for corner in 0..3 {
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    if group_set.contains(&neighbor) && !seen.contains(&neighbor) {
                        seen.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        components.push(comp);
    }

    let mut out = Vec::new();
    for comp in components {
        if let Some(disk) = make_single_disk_or_split(
            mesh,
            &comp,
            cut_costs,
            seed_cuts,
            depth,
            quad_ctx,
            hard_crease_deg,
        ) {
            out.extend(disk);
        }
    }
    out
}

fn make_single_disk_or_split(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    cut_costs: &[f64],
    seed_cuts: &HashSet<usize>,
    depth: usize,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> Option<Vec<ChartDisk>> {
    if comp_faces.is_empty() {
        return None;
    }
    if comp_faces.len() == 1 {
        let face_id = comp_faces[0];
        let global_tri = mesh.faces[face_id];
        let local_positions = vec![
            mesh.positions[global_tri[0]],
            mesh.positions[global_tri[1]],
            mesh.positions[global_tri[2]],
        ];
        return Some(vec![ChartDisk {
            global_faces: vec![face_id],
            local_positions,
            local_faces: vec![[0, 1, 2]],
            local_to_global_vert: global_tri.to_vec(),
            boundary_loop: vec![0, 1, 2],
            local_edge_cut_costs: HashMap::default(),
        }]);
    }

    let mut face_to_local: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(comp_faces.len(), Default::default());
    for (local_id, &global_face) in comp_faces.iter().enumerate() {
        face_to_local.insert(global_face, local_id);
    }

    // Collect chart-internal edges (both faces in comp_faces) and chart boundary edges.
    let mut interior_edges: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut interior_edge_set: HashSet<usize> = HashSet::default();
    let mut forced_cut_edges: Vec<usize> = Vec::new();
    let mut pinned_verts: HashSet<usize> = HashSet::default();

    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        for corner in 0..3 {
            let edge_id = mesh.face_edge_indices[global_f][corner];
            let edge = &mesh.edges[edge_id];
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&neighbor_local) = face_to_local.get(&neighbor) {
                    if local_f < neighbor_local {
                        if edge.is_forced_seam {
                            forced_cut_edges.push(edge_id);
                            pinned_verts.insert(edge.vertex_a);
                            pinned_verts.insert(edge.vertex_b);
                        } else {
                            interior_edges.push((edge_id, local_f, neighbor_local, cut_costs[edge_id]));
                            interior_edge_set.insert(edge_id);
                        }
                    }
                    continue;
                }
            }
            pinned_verts.insert(edge.vertex_a);
            pinned_verts.insert(edge.vertex_b);
        }
    }

    let mut cut_edge_ids: HashSet<usize> = HashSet::default();
    for &edge_id in &forced_cut_edges {
        cut_edge_ids.insert(edge_id);
    }
    for &edge_id in seed_cuts {
        if interior_edge_set.contains(&edge_id) {
            let edge = &mesh.edges[edge_id];
            if !edge.is_locked_interior {
                cut_edge_ids.insert(edge_id);
                pinned_verts.insert(edge.vertex_a);
                pinned_verts.insert(edge.vertex_b);
            }
        }
    }

    // Dual Maximum Spanning Tree helper: keeps high-cost edges uncut and puts low-cost
    // non-tree edges into the cut-graph, pruning unpinned leaf branches.
    let compute_mst_cuts = |existing_cuts: &HashSet<usize>, virtual_bnd: bool| -> Vec<usize> {
        let mut sorted_edges: Vec<(usize, usize, usize, f64)> = interior_edges
            .iter()
            .copied()
            .filter(|(eid, _, _, _)| !existing_cuts.contains(eid))
            .collect();
        sorted_edges.sort_by(|first, second| {
            second.3.partial_cmp(&first.3).unwrap_or(Ordering::Equal)
        });
        let mut dsu = DisjointSet::new(comp_faces.len());
        let mut mst_cuts: HashSet<usize> = HashSet::default();
        for &(edge_id, face_a, face_b, _) in &sorted_edges {
            if !dsu.union(face_a, face_b) {
                mst_cuts.insert(edge_id);
            }
        }

        // If the component is completely closed (no boundary vertices), seed a short low-cost slit
        // strictly along existing non-tree edges (`mst_cuts`) so the dual spanning tree stays intact
        // and the component cannot shatter into disconnected cycles.
        let mut local_pinned: HashSet<usize> = HashSet::default();
        if pinned_verts.is_empty() && !mst_cuts.is_empty() {
            let mut cheap_adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
            let mut seed_edge_opt: Option<(usize, f64)> = None;
            for &eid in &mst_cuts {
                let edge = &mesh.edges[eid];
                let cost = cut_costs[eid];
                if seed_edge_opt.is_none_or(|best| cost < best.1) {
                    seed_edge_opt = Some((eid, cost));
                }
                cheap_adj.entry(edge.vertex_a).or_default().push((edge.vertex_b, eid));
                cheap_adj.entry(edge.vertex_b).or_default().push((edge.vertex_a, eid));
            }

            if let Some((seed_edge, _)) = seed_edge_opt {
                let mut end_a = mesh.edges[seed_edge].vertex_a;
                let mut end_b = mesh.edges[seed_edge].vertex_b;
                let mut used_verts: HashSet<usize> = [end_a, end_b].into_iter().collect();
                let target_slit_edges =
                    (comp_faces.len() as f64).sqrt().round().clamp(4.0, 22.0) as usize;

                for step in 1..target_slit_edges {
                    let tip = if step % 2 == 1 { end_a } else { end_b };
                    let mut best_next: Option<(usize, usize, f64)> = None;
                    if let Some(nbrs) = cheap_adj.get(&tip) {
                        for &(nxt_v, eid) in nbrs {
                            if !used_verts.contains(&nxt_v) {
                                let cost = cut_costs[eid] / mesh.edges[eid].length.max(1e-6);
                                if best_next.is_none_or(|b| cost < b.2) {
                                    best_next = Some((nxt_v, eid, cost));
                                }
                            }
                        }
                    }
                    if let Some((nxt_v, _eid, _)) = best_next {
                        used_verts.insert(nxt_v);
                        if step % 2 == 1 {
                            end_a = nxt_v;
                        } else {
                            end_b = nxt_v;
                        }
                    } else {
                        break;
                    }
                }
                local_pinned.insert(end_a);
                local_pinned.insert(end_b);
            }
        } else if virtual_bnd {
            local_pinned.insert(usize::MAX);
        } else {
            local_pinned = pinned_verts.clone();
        }

        // Prune leaf vertices of cut-graph that are not pinned.
        loop {
            let mut degree: HashMap<usize, Vec<usize>> = HashMap::default();
            for &eid in &mst_cuts {
                let edge = &mesh.edges[eid];
                let va = if virtual_bnd && pinned_verts.contains(&edge.vertex_a) {
                    usize::MAX
                } else {
                    edge.vertex_a
                };
                let vb = if virtual_bnd && pinned_verts.contains(&edge.vertex_b) {
                    usize::MAX
                } else {
                    edge.vertex_b
                };
                degree.entry(va).or_default().push(eid);
                if vb != va {
                    degree.entry(vb).or_default().push(eid);
                }
            }
            let mut to_remove = Vec::new();
            for (vert, eids) in &degree {
                if !local_pinned.contains(vert) && eids.len() == 1 {
                    to_remove.push(eids[0]);
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for eid in to_remove {
                mst_cuts.remove(&eid);
            }
        }

        mst_cuts.into_iter().collect()
    };

    // Only seed Dual MST cuts immediately for closed components with no boundary.
    // Bounded components start from forced cuts and resolve holes/handles on demand,
    // avoiding spurious Dual MST chords between boundary vertices.
    if pinned_verts.is_empty() {
        for eid in compute_mst_cuts(&cut_edge_ids, false) {
            cut_edge_ids.insert(eid);
        }
    }

    let mut tried_mst_fallback = pinned_verts.is_empty();

    // Stitch boundary loops or break residual non-disk topology iteratively.
    for _iter in 0..24 {
        let built = materialize_cut_chart(
            mesh,
            comp_faces,
            &face_to_local,
            &cut_edge_ids,
            cut_costs,
            quad_ctx,
            hard_crease_deg,
        );
        match built {
            MaterializedChart::Disk(disk) => return Some(vec![disk]),
            MaterializedChart::Disconnected => {
                // Splitting occurred along cuts: recursively convert sub-components to disks.
                return Some(split_by_cut_edges_and_recurse(
                    mesh,
                    comp_faces,
                    &face_to_local,
                    &cut_edge_ids,
                    cut_costs,
                    seed_cuts,
                    depth + 1,
                    quad_ctx,
                    hard_crease_deg,
                ));
            }
            MaterializedChart::NeedsHandleCut => {
                if !tried_mst_fallback {
                    tried_mst_fallback = true;
                    let mut added = false;
                    for eid in compute_mst_cuts(&cut_edge_ids, true) {
                        if interior_edge_set.contains(&eid) && cut_edge_ids.insert(eid) {
                            added = true;
                        }
                    }
                    if added {
                        continue;
                    }
                }
                break;
            }
            MaterializedChart::NeedsExtraCuts(extra_edges) => {
                let mut added = false;
                for eid in extra_edges {
                    if interior_edge_set.contains(&eid) && cut_edge_ids.insert(eid) {
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
    }

    // Safe fallback if a bizarre degenerate component could not converge: split faces in half via BFS.
    if depth < 8 && comp_faces.len() >= 2 {
        let (half_a, half_b) = split_faces_bfs(mesh, comp_faces, &face_to_local);
        let mut combined = Vec::new();
        if let Some(mut left) = make_single_disk_or_split(
            mesh,
            &half_a,
            cut_costs,
            seed_cuts,
            depth + 1,
            quad_ctx,
            hard_crease_deg,
        ) {
            combined.append(&mut left);
        }
        if let Some(mut right) = make_single_disk_or_split(
            mesh,
            &half_b,
            cut_costs,
            seed_cuts,
            depth + 1,
            quad_ctx,
            hard_crease_deg,
        ) {
            combined.append(&mut right);
        }
        return Some(combined);
    }

    None
}

enum MaterializedChart {
    Disk(ChartDisk),
    Disconnected,
    NeedsHandleCut,
    NeedsExtraCuts(Vec<usize>),
}

fn materialize_cut_chart(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
    cut_edge_ids: &HashSet<usize>,
    cut_costs: &[f64],
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> MaterializedChart {
    let face_count = comp_faces.len();

    // First verify that `comp_faces` stays connected when crossing non-cut interior edges.
    let mut visited = vec![false; face_count];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    let mut reached = 0usize;
    while let Some(local_f) = queue.pop_front() {
        reached += 1;
        let global_f = comp_faces[local_f];
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[global_f][corner];
            if cut_edge_ids.contains(&eid) {
                continue;
            }
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = face_to_local.get(&neighbor) {
                    if !visited[n_local] {
                        visited[n_local] = true;
                        queue.push_back(n_local);
                    }
                }
            }
        }
    }
    if reached != face_count {
        return MaterializedChart::Disconnected;
    }

    // Union corners across non-cut interior edges to form local chart vertices.
    let corner_count = face_count * 3;
    let mut corner_dsu = DisjointSet::new(corner_count);
    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[global_f][corner];
            if cut_edge_ids.contains(&eid) {
                continue;
            }
            let Some(neighbor) = mesh.face_neighbors[global_f][corner] else {
                continue;
            };
            let Some(&n_local) = face_to_local.get(&neighbor) else {
                continue;
            };
            if local_f >= n_local {
                continue;
            }
            let va = mesh.faces[global_f][corner];
            let vb = mesh.faces[global_f][(corner + 1) % 3];
            for n_corner in 0..3 {
                let na = mesh.faces[neighbor][n_corner];
                let nb = mesh.faces[neighbor][(n_corner + 1) % 3];
                if na == va && nb == vb {
                    corner_dsu.union(local_f * 3 + corner, n_local * 3 + n_corner);
                    corner_dsu.union(local_f * 3 + (corner + 1) % 3, n_local * 3 + (n_corner + 1) % 3);
                    break;
                } else if na == vb && nb == va {
                    corner_dsu.union(local_f * 3 + corner, n_local * 3 + (n_corner + 1) % 3);
                    corner_dsu.union(local_f * 3 + (corner + 1) % 3, n_local * 3 + n_corner);
                    break;
                }
            }
        }
    }

    let mut root_to_local_vert: HashMap<usize, usize> = HashMap::default();
    let mut local_positions = Vec::new();
    let mut local_to_global_vert = Vec::new();
    let mut local_faces = Vec::with_capacity(face_count);

    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        let mut tri = [0usize; 3];
        for corner in 0..3 {
            let root = corner_dsu.find(local_f * 3 + corner);
            let local_v = if let Some(&existing) = root_to_local_vert.get(&root) {
                existing
            } else {
                let next_v = local_positions.len();
                let global_v = mesh.faces[global_f][corner];
                local_positions.push(mesh.positions[global_v]);
                local_to_global_vert.push(global_v);
                root_to_local_vert.insert(root, next_v);
                next_v
            };
            tri[corner] = local_v;
        }
        local_faces.push(tri);
    }

    // Build boundary half-edges and edge count on the materialized chart.
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::default();
    let mut edge_global_id: HashMap<(usize, usize), usize> = HashMap::default();
    let mut local_edge_cut_costs: HashMap<(usize, usize), f64> = HashMap::default();
    let mut directed_half_edges: HashMap<(usize, usize), usize> = HashMap::default();

    for (local_f, tri) in local_faces.iter().enumerate() {
        let global_f = comp_faces[local_f];
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            *edge_counts.entry(key).or_default() += 1;
            let global_eid = mesh.face_edge_indices[global_f][corner];
            edge_global_id.insert(key, global_eid);
            local_edge_cut_costs.insert(key, cut_costs[global_eid]);
            *directed_half_edges.entry((va, vb)).or_default() += 1;
        }
    }

    let vert_count = local_positions.len();
    let edge_count = edge_counts.len();
    let euler = vert_count as isize - edge_count as isize + face_count as isize;

    // Boundary directed edges: (va -> vb) where edge_counts[(min,max)] == 1.
    let mut boundary_next: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut boundary_edge_count = 0usize;
    for tri in &local_faces {
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                boundary_next.entry(va).or_default().push(vb);
                boundary_edge_count += 1;
            }
        }
    }

    if boundary_edge_count == 0 {
        // Still closed: pick cheapest interior edge in the chart to cut open.
        if let Some((&(va, vb), &global_eid)) = edge_global_id
            .iter()
            .min_by(|(ka, _), (kb, _)| {
                let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
                let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
                let _ = (va_check(ka), va_check(kb));
                cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
            })
        {
            let _ = (va, vb);
            return MaterializedChart::NeedsExtraCuts(vec![global_eid]);
        }
    }

    // Check for boundary pinch vertices (out-degree > 1) -> split at interior edge incident to pinch.
    for (&vert, outs) in &boundary_next {
        if outs.len() > 1 {
            let mut best_unlocked: Option<(usize, f64)> = None;
            let mut best_fallback: Option<(usize, f64)> = None;
            for (&(va, vb), &global_eid) in &edge_global_id {
                if (va == vert || vb == vert) && edge_counts.get(&(va, vb)).copied().unwrap_or(0) == 2 {
                    let cost = cut_costs[global_eid];
                    if !mesh.edges[global_eid].is_locked_interior {
                        if best_unlocked.is_none_or(|best| cost < best.1) {
                            best_unlocked = Some((global_eid, cost));
                        }
                    } else if best_fallback.is_none_or(|best| cost < best.1) {
                        best_fallback = Some((global_eid, cost));
                    }
                }
            }
            if let Some((eid, _)) = best_unlocked.or(best_fallback) {
                return MaterializedChart::NeedsExtraCuts(vec![eid]);
            }
        }
    }

    // Trace all boundary loops cleanly.
    let mut visited_bnd: HashSet<usize> = HashSet::default();
    let mut loops: Vec<Vec<usize>> = Vec::new();
    let mut start_verts: Vec<usize> = boundary_next.keys().copied().collect();
    start_verts.sort_unstable();

    for start in start_verts {
        if visited_bnd.contains(&start) {
            continue;
        }
        let mut loop_verts = Vec::new();
        let mut current = start;
        while !visited_bnd.contains(&current) {
            visited_bnd.insert(current);
            loop_verts.push(current);
            if let Some(nxts) = boundary_next.get(&current) {
                current = nxts[0];
            } else {
                break;
            }
        }
        if loop_verts.len() >= 3 {
            loops.push(loop_verts);
        }
    }

    if loops.len() == 1 && euler == 1 {
        return MaterializedChart::Disk(ChartDisk {
            global_faces: comp_faces.to_vec(),
            local_positions,
            local_faces,
            local_to_global_vert,
            boundary_loop: loops.into_iter().next().unwrap(),
            local_edge_cut_costs,
        });
    }

    // Multiple boundary loops: connect loop 0 to any other loop via a straight, least-visible
    // meridian edge loop (forbidding interior quad diagonals so strips unroll into quad grids).
    if loops.len() > 1 {
        let other_set: HashSet<usize> = loops[1..]
            .iter()
            .flat_map(|lp| lp.iter().copied())
            .collect();
        let path_edges = find_straight_cut_path(
            mesh,
            &local_positions,
            &local_to_global_vert,
            &edge_counts,
            &edge_global_id,
            cut_costs,
            &loops[0],
            &other_set,
            false,
            quad_ctx,
            hard_crease_deg,
        )
        .or_else(|| {
            find_straight_cut_path(
                mesh,
                &local_positions,
                &local_to_global_vert,
                &edge_counts,
                &edge_global_id,
                cut_costs,
                &loops[0],
                &other_set,
                true,
                quad_ctx,
                hard_crease_deg,
            )
        });
        if let Some(path_edges) = path_edges {
            if !path_edges.is_empty() {
                return MaterializedChart::NeedsExtraCuts(path_edges);
            }
        }
    }

    // Residual higher-genus / non-disk edge case: try MST handle opening first, or cut cheapest interior edge.
    if loops.len() == 1 && euler < 1 {
        return MaterializedChart::NeedsHandleCut;
    }
    if let Some((&_, &global_eid)) = edge_global_id
        .iter()
        .filter(|(key, &eid)| {
            edge_counts.get(key).copied().unwrap_or(0) == 2 && !mesh.edges[eid].is_locked_interior
        })
        .min_by(|(ka, _), (kb, _)| {
            let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
            let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
            cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
        })
        .or_else(|| {
            edge_global_id
                .iter()
                .filter(|(key, _)| edge_counts.get(key).copied().unwrap_or(0) == 2)
                .min_by(|(ka, _), (kb, _)| {
                    let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
                    let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
                    cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
                })
        })
    {
        return MaterializedChart::NeedsExtraCuts(vec![global_eid]);
    }

    MaterializedChart::Disconnected
}

#[inline]
fn va_check(pair: &(usize, usize)) -> usize {
    pair.0
}

#[derive(Clone, Copy)]
struct HalfEdgeStep {
    from_v: usize,
    to_v: usize,
    global_eid: usize,
    base_cost: f64,
    dir: [f64; 3],
}

/// Finds a turn-angle-penalized, least-visible cut path from `source_loop` to `target_verts`
/// over local chart interior edges. When `allow_locked` is `false`, `is_locked_interior` quad
/// diagonals are skipped so edge-loop meridians stay aligned with quad topology.
#[allow(clippy::too_many_arguments)]
fn find_straight_cut_path(
    mesh: &PreparedMesh,
    local_positions: &[[f64; 3]],
    local_to_global_vert: &[usize],
    edge_counts: &HashMap<(usize, usize), usize>,
    edge_global_id: &HashMap<(usize, usize), usize>,
    cut_costs: &[f64],
    source_loop: &[usize],
    target_verts: &HashSet<usize>,
    allow_locked: bool,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    _hard_crease_deg: Option<f64>,
) -> Option<Vec<usize>> {
    const TURN_WEIGHT: f64 = 4.0;
    let vert_count = local_positions.len();
    if vert_count == 0 || source_loop.is_empty() || target_verts.is_empty() {
        return None;
    }

    let source_set: HashSet<usize> = source_loop.iter().copied().collect();
    let mut bnd_tangent: HashMap<usize, [f64; 3]> = HashMap::default();
    let n_bnd = source_loop.len();
    if n_bnd >= 3 {
        for (i, &v) in source_loop.iter().enumerate() {
            let vp = source_loop[(i + n_bnd - 1) % n_bnd];
            let vn = source_loop[(i + 1) % n_bnd];
            let (tan, len) = normalize3(sub3(local_positions[vn], local_positions[vp]));
            if len > 1e-12 {
                bnd_tangent.insert(v, tan);
            }
        }
    }

    let mut half_edges: Vec<HalfEdgeStep> = Vec::new();
    let mut out_hes: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for (&(va, vb), &global_eid) in edge_global_id {
        if edge_counts.get(&(va, vb)).copied().unwrap_or(0) != 2 {
            continue;
        }
        if !allow_locked && mesh.edges[global_eid].is_locked_interior {
            continue;
        }
        let (dir_ab, len) = normalize3(sub3(local_positions[vb], local_positions[va]));
        if len <= 1e-12 {
            continue;
        }
        let vis_norm = (cut_costs[global_eid] / len).clamp(0.05, 1.5);
        let mid_mult = if let Some((_, sym)) = quad_ctx {
            if sym.active && sym.is_midline_edge[global_eid] {
                0.55
            } else {
                1.0
            }
        } else {
            1.0
        };
        let base_cost = len * (0.25 + 0.75 * vis_norm) * mid_mult;

        let he_ab = half_edges.len();
        half_edges.push(HalfEdgeStep {
            from_v: va,
            to_v: vb,
            global_eid,
            base_cost,
            dir: dir_ab,
        });
        out_hes[va].push(he_ab);

        let he_ba = half_edges.len();
        half_edges.push(HalfEdgeStep {
            from_v: vb,
            to_v: va,
            global_eid,
            base_cost,
            dir: scale3(dir_ab, -1.0),
        });
        out_hes[vb].push(he_ba);
    }

    if half_edges.is_empty() {
        return None;
    }

    let mut dist = vec![f64::INFINITY; half_edges.len()];
    let mut parent_he: Vec<Option<usize>> = vec![None; half_edges.len()];
    let mut heap = BinaryHeap::new();

    for &src in source_loop {
        let tan_opt = bnd_tangent.get(&src).copied();
        for &he_idx in &out_hes[src] {
            let nxt = half_edges[he_idx].to_v;
            if source_set.contains(&nxt) && !target_verts.contains(&nxt) {
                continue;
            }
            let perp_pen = if let Some(tan) = tan_opt {
                1.0 + 2.0 * dot3(half_edges[he_idx].dir, tan).abs()
            } else {
                1.0
            };
            let cost = half_edges[he_idx].base_cost * perp_pen;
            if cost < dist[he_idx] {
                dist[he_idx] = cost;
                heap.push(HeapItem {
                    cost,
                    vertex: he_idx,
                });
            }
        }
    }

    let mut goal_he: Option<usize> = None;
    while let Some(HeapItem { cost, vertex: he_idx }) = heap.pop() {
        if cost > dist[he_idx] {
            continue;
        }
        let cur_he = half_edges[he_idx];
        if target_verts.contains(&cur_he.to_v) {
            goal_he = Some(he_idx);
            break;
        }
        for &nxt_idx in &out_hes[cur_he.to_v] {
            let nxt_he = half_edges[nxt_idx];
            if nxt_he.to_v == cur_he.from_v {
                continue;
            }
            if source_set.contains(&nxt_he.to_v) && !target_verts.contains(&nxt_he.to_v) {
                continue;
            }
            let next_cost = if let Some((qg, _)) = quad_ctx {
                let turn = (1.0 - dot3(cur_he.dir, nxt_he.dir)).clamp(0.0, 2.0);
                let cur_gv = local_to_global_vert[cur_he.to_v];
                if qg.opposite_edge(cur_gv, cur_he.global_eid) == Some(nxt_he.global_eid) {
                    cost + nxt_he.base_cost * (1.0 + 0.5 * turn)
                } else if qg.is_v4_quad[cur_gv] {
                    cost + nxt_he.base_cost * (1.0 + (TURN_WEIGHT + 0.5) * turn)
                } else {
                    cost + nxt_he.base_cost * (1.0 + TURN_WEIGHT * turn)
                }
            } else {
                let turn = (1.0 - dot3(cur_he.dir, nxt_he.dir)).max(0.0);
                cost + nxt_he.base_cost * (1.0 + TURN_WEIGHT * turn)
            };
            if next_cost < dist[nxt_idx] {
                dist[nxt_idx] = next_cost;
                parent_he[nxt_idx] = Some(he_idx);
                heap.push(HeapItem {
                    cost: next_cost,
                    vertex: nxt_idx,
                });
            }
        }
    }

    let mut cur = goal_he?;
    let mut path_edges = Vec::new();
    loop {
        path_edges.push(half_edges[cur].global_eid);
        if let Some(prev) = parent_he[cur] {
            cur = prev;
        } else {
            break;
        }
    }
    Some(path_edges)
}

pub(crate) fn cut_cup_disk_along_meridian_with_quad_loops(
    mesh: &PreparedMesh,
    disk: &ChartDisk,
    cut_costs: &[f64],
    axis_hint: Option<[f64; 3]>,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> Option<ChartDisk> {
    let vert_count = disk.local_positions.len();
    let face_count = disk.global_faces.len();
    if vert_count < 6 || face_count < 12 || disk.boundary_loop.len() < 4 {
        return None;
    }

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::default();
    let mut edge_global_id: HashMap<(usize, usize), usize> = HashMap::default();
    for (local_f, tri) in disk.local_faces.iter().enumerate() {
        let global_f = disk.global_faces[local_f];
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            *edge_counts.entry(key).or_default() += 1;
            edge_global_id.insert(key, mesh.face_edge_indices[global_f][corner]);
        }
    }

    let mut vert_adj: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for (&(va, vb), &global_eid) in &edge_global_id {
        if edge_counts.get(&(va, vb)).copied().unwrap_or(0) == 2
            && !mesh.edges[global_eid].is_locked_interior
        {
            vert_adj[va].push(vb);
            vert_adj[vb].push(va);
        }
    }

    let mut hop_dist = vec![usize::MAX; vert_count];
    let mut q = VecDeque::new();
    let mut bnd_centroid = [0.0, 0.0, 0.0];
    for &bv in &disk.boundary_loop {
        if bv < vert_count {
            hop_dist[bv] = 0;
            q.push_back(bv);
            bnd_centroid = add3(bnd_centroid, disk.local_positions[bv]);
        }
    }
    bnd_centroid = scale3(bnd_centroid, 1.0 / disk.boundary_loop.len().max(1) as f64);

    while let Some(v) = q.pop_front() {
        let d = hop_dist[v];
        for &nbr in &vert_adj[v] {
            if hop_dist[nbr] == usize::MAX {
                hop_dist[nbr] = d + 1;
                q.push_back(nbr);
            }
        }
    }

    let mut apex_v: Option<usize> = None;
    let mut best_score = (0usize, f64::NEG_INFINITY);
    for (v, &d) in hop_dist.iter().enumerate() {
        if d == usize::MAX || d < 2 {
            continue;
        }
        let axial_dist = if let Some(ax) = axis_hint {
            dot3(sub3(disk.local_positions[v], bnd_centroid), ax).abs()
        } else {
            norm_sq3(sub3(disk.local_positions[v], bnd_centroid)).sqrt()
        };
        if d > best_score.0 || (d == best_score.0 && axial_dist > best_score.1) {
            best_score = (d, axial_dist);
            apex_v = Some(v);
        }
    }

    let target_v = apex_v?;
    let mut target_set = HashSet::default();
    target_set.insert(target_v);

    let slit_edges = find_straight_cut_path(
        mesh,
        &disk.local_positions,
        &disk.local_to_global_vert,
        &edge_counts,
        &edge_global_id,
        cut_costs,
        &disk.boundary_loop,
        &target_set,
        false,
        quad_ctx,
        hard_crease_deg,
    )?;
    if slit_edges.is_empty() {
        return None;
    }

    let mut face_to_local: HashMap<usize, usize> = HashMap::default();
    for (local_id, &global_face) in disk.global_faces.iter().enumerate() {
        face_to_local.insert(global_face, local_id);
    }

    let mut cut_edge_ids: HashSet<usize> = HashSet::default();
    for (local_f, &global_f) in disk.global_faces.iter().enumerate() {
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[global_f][corner];
            if let Some(nbr) = mesh.face_neighbors[global_f][corner] {
                if let Some(&nbr_local) = face_to_local.get(&nbr) {
                    if local_f < nbr_local && mesh.edges[eid].is_forced_seam {
                        cut_edge_ids.insert(eid);
                    }
                }
            }
        }
    }
    cut_edge_ids.extend(slit_edges);

    match materialize_cut_chart(
        mesh,
        &disk.global_faces,
        &face_to_local,
        &cut_edge_ids,
        cut_costs,
        quad_ctx,
        hard_crease_deg,
    ) {
        MaterializedChart::Disk(new_disk) => Some(new_disk),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn split_by_cut_edges_and_recurse(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
    cut_edge_ids: &HashSet<usize>,
    cut_costs: &[f64],
    seed_cuts: &HashSet<usize>,
    depth: usize,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> Vec<ChartDisk> {
    let face_count = comp_faces.len();
    let mut visited = vec![false; face_count];
    let mut sub_groups: Vec<Vec<usize>> = Vec::new();
    for seed in 0..face_count {
        if visited[seed] {
            continue;
        }
        let mut sub = Vec::new();
        let mut queue = VecDeque::new();
        visited[seed] = true;
        queue.push_back(seed);
        while let Some(local_f) = queue.pop_front() {
            let global_f = comp_faces[local_f];
            sub.push(global_f);
            for corner in 0..3 {
                let eid = mesh.face_edge_indices[global_f][corner];
                if cut_edge_ids.contains(&eid) {
                    continue;
                }
                if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                    if let Some(&n_local) = face_to_local.get(&neighbor) {
                        if !visited[n_local] {
                            visited[n_local] = true;
                            queue.push_back(n_local);
                        }
                    }
                }
            }
        }
        sub_groups.push(sub);
    }

    let mut out = Vec::new();
    for sub in sub_groups {
        out.extend(cut_group_to_disks_with_quad_loops(
            mesh,
            &sub,
            cut_costs,
            seed_cuts,
            depth,
            quad_ctx,
            hard_crease_deg,
        ));
    }
    out
}

pub fn split_faces_bfs(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
) -> (Vec<usize>, Vec<usize>) {
    let mut group_to_locals: HashMap<u32, Vec<usize>> = HashMap::with_capacity_and_hasher(comp_faces.len(), Default::default());
    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        group_to_locals
            .entry(mesh.face_groups[global_f])
            .or_default()
            .push(local_f);
    }

    let target = comp_faces.len() / 2;
    let mut visited = vec![false; comp_faces.len()];
    let mut queue = VecDeque::new();
    let seed_group = mesh.face_groups[comp_faces[0]];
    if let Some(members) = group_to_locals.get(&seed_group) {
        for &member_local in members {
            visited[member_local] = true;
            queue.push_back(member_local);
        }
    }
    let mut half_a = Vec::with_capacity(target);

    while let Some(local_f) = queue.pop_front() {
        let global_f = comp_faces[local_f];
        half_a.push(global_f);
        if half_a.len() >= target && queue.is_empty() {
            break;
        }
        for corner in 0..3 {
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = face_to_local.get(&neighbor) {
                    if !visited[n_local] {
                        let neighbor_group = mesh.face_groups[neighbor];
                        if let Some(members) = group_to_locals.get(&neighbor_group) {
                            for &member_local in members {
                                if !visited[member_local] {
                                    visited[member_local] = true;
                                    queue.push_back(member_local);
                                }
                            }
                        }
                    }
                }
            }
        }
        if half_a.len() >= target {
            // Keep remaining faces only if they share a polygon group already started in half_a.
            let started_groups: HashSet<u32> =
                half_a.iter().map(|&fid| mesh.face_groups[fid]).collect();
            while let Some(extra_local) = queue.pop_front() {
                let extra_global = comp_faces[extra_local];
                if started_groups.contains(&mesh.face_groups[extra_global]) {
                    half_a.push(extra_global);
                }
            }
            break;
        }
    }

    let half_a_set: HashSet<usize> = half_a.iter().copied().collect();
    let half_b: Vec<usize> = comp_faces
        .iter()
        .copied()
        .filter(|fid| !half_a_set.contains(fid))
        .collect();
    (half_a, half_b)
}
