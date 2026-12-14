use crate::fast_hash::{HashMap, HashSet};
use std::collections::{BinaryHeap, VecDeque};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::mesh::{cross3, dot3, norm_sq3, sub3, PreparedMesh};
use crate::organic::split_distorted_chart_organic;
use crate::quad_loops::{
    merge_coaxial_tube_charts, open_organic_region_to_disks, QuadLoopGraph, XSymmetryMap,
};
use crate::segment::{
    analyze_tubular_axis, cut_cup_disk_along_meridian_with_quad_loops, cut_group_to_disks,
    cut_group_to_disks_with_quad_loops, measure_seam_jaggedness,
    straighten_chart_seams_with_organic, ChartDisk,
};
use crate::UnwrapConfig;

pub struct ParameterizeOutcome {
    pub charts: Vec<ParameterizedChart>,
    pub split_count: usize,
    pub pre_merge_chart_count: usize,
    pub absorbed_chart_count: usize,
    pub post_slim_mean_turn_deg: f64,
    pub post_slim_sharp_turn_pct: f64,
    pub final_mean_turn_deg: f64,
    pub final_sharp_turn_pct: f64,
    pub chains_straightened: usize,
    pub rectified_chart_count: usize,
    pub cup_slits_cut: usize,
    pub pct_over_1_5x: f64,
    pub max_stretch: f64,
}

#[derive(Debug, Clone)]
pub struct ParameterizedChart {
    pub disk: ChartDisk,
    pub uvs: Vec<[f64; 2]>,
    pub sym_dirichlet_mean: f64,
    pub sym_dirichlet_p95: f64,
    pub area_3d: f64,
    pub has_defects: bool,
    pub axis_aligned: bool,
    pub lock_orientation: bool,
}

#[inline]
fn effective_sd_limits(config: &UnwrapConfig) -> (f64, f64) {
    match config.seam_bias {
        0 => (config.sd_mean_limit.min(2.8), config.sd_limit.min(4.2)),
        2 => (config.sd_mean_limit.max(5.2), config.sd_limit.max(8.0)),
        _ => (config.sd_mean_limit, config.sd_limit),
    }
}

#[derive(Clone, Copy)]
struct TriFrame {
    dm_inv: [[f64; 2]; 2],
    area_3d: f64,
    grad: [[f64; 2]; 3],
}

fn run_slim_and_bisection(
    mesh: &PreparedMesh,
    initial_disks: Vec<ChartDisk>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
    base_depth: usize,
    organic_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
) -> (Vec<ParameterizedChart>, usize) {
    let empty_seeds = HashSet::default();
    let hard_crease_opt = if config.organic_mode {
        None
    } else {
        organic_ctx.map(|_| config.hard_crease_deg)
    };
    let (sd_mean_lim, sd_p95_lim) = effective_sd_limits(config);
    let mut split_count = 0usize;
    let mut batch: Vec<(ChartDisk, usize)> = initial_disks
        .into_iter()
        .map(|disk| (disk, base_depth))
        .collect();
    let mut finished: Vec<ParameterizedChart> = Vec::new();

    while !batch.is_empty() {
        let eval_one = |(disk, depth): (ChartDisk, usize)| -> (ParameterizedChart, usize) {
            (parameterize_single_disk_with_iters(&disk, config.slim_iters), depth)
        };

        #[cfg(feature = "parallel")]
        let mut evaluated: Vec<(ParameterizedChart, usize)> =
            batch.into_par_iter().map(eval_one).collect();
        #[cfg(not(feature = "parallel"))]
        let mut evaluated: Vec<(ParameterizedChart, usize)> =
            batch.into_iter().map(eval_one).collect();

        let mut needs_split = vec![false; evaluated.len()];
        let mut has_defects_vec = vec![false; evaluated.len()];
        for (idx, (chart, depth)) in evaluated.iter_mut().enumerate() {
            if chart.has_defects {
                let guarded =
                    parameterize_single_disk_guarded_with_iters(&chart.disk, config.slim_iters);
                if !guarded.has_defects
                    && guarded.sym_dirichlet_p95 <= sd_p95_lim
                    && guarded.sym_dirichlet_mean <= sd_mean_lim
                {
                    *chart = guarded;
                }
            }
            let has_defects = chart.has_defects;
            has_defects_vec[idx] = has_defects;
            let max_depth = config.max_split_depth
                + if has_defects {
                    if chart.disk.local_faces.len() >= 12 { 8 } else { 4 }
                } else {
                    0
                };
            needs_split[idx] = *depth < max_depth
                && chart.disk.local_faces.len() >= 4
                && (has_defects
                    || (chart.disk.local_faces.len() >= 48
                        && (chart.sym_dirichlet_p95 > sd_p95_lim
                            || chart.sym_dirichlet_mean > sd_mean_lim)));
        }

        // Pair bilateral mirror-twin charts so SLIM splits stay X-symmetric in `organic_mode`.
        let mut twin_of = vec![None; evaluated.len()];
        if let Some((_, sym)) = organic_ctx {
            if sym.active && evaluated.len() >= 2 {
                let mut face_to_eval: HashMap<usize, usize> = HashMap::default();
                for (idx, (chart, _)) in evaluated.iter().enumerate() {
                    for &gf in &chart.disk.global_faces {
                        face_to_eval.insert(gf, idx);
                    }
                }
                for (idx, (chart, _)) in evaluated.iter().enumerate() {
                    if twin_of[idx].is_some() || chart.disk.global_faces.is_empty() {
                        continue;
                    }
                    let mut votes: HashMap<usize, usize> = HashMap::default();
                    for &gf in &chart.disk.global_faces {
                        if let Some(mf) = sym.mirror_face[gf] {
                            if let Some(&o_idx) = face_to_eval.get(&mf) {
                                if o_idx != idx {
                                    *votes.entry(o_idx).or_default() += 1;
                                }
                            }
                        }
                    }
                    if let Some((&twin_idx, &hits)) = votes.iter().max_by_key(|&(_, &c)| c) {
                        if twin_of[twin_idx].is_none()
                            && hits * 2 >= chart.disk.global_faces.len()
                        {
                            twin_of[idx] = Some(twin_idx);
                            twin_of[twin_idx] = Some(idx);
                        }
                    }
                }
            }
        }

        let mut next_batch = Vec::new();
        let mut handled = vec![false; evaluated.len()];
        for i in 0..evaluated.len() {
            if handled[i] {
                continue;
            }
            let depth_i = evaluated[i].1;
            if let Some(j) = twin_of[i].filter(|&j| !handled[j]) {
                if needs_split[i] || needs_split[j] {
                    if let Some((qg, sym)) = organic_ctx {
                        let split_opt = if config.organic_mode {
                            split_distorted_chart_organic(
                                mesh,
                                &evaluated[i].0,
                                qg,
                                sym,
                                cut_costs,
                                config.min_island_faces,
                            )
                            .or_else(|| split_distorted_chart(mesh, &evaluated[i].0, cut_costs))
                        } else {
                            split_distorted_chart(mesh, &evaluated[i].0, cut_costs)
                        };
                        if let Some((pa, pb)) = split_opt {
                            if !pa.is_empty() && !pb.is_empty() {
                                let j_set: HashSet<usize> =
                                    evaluated[j].0.disk.global_faces.iter().copied().collect();
                                let ma: Vec<usize> = pa
                                    .iter()
                                    .filter_map(|&f| sym.mirror_face[f])
                                    .filter(|mf| j_set.contains(mf))
                                    .collect();
                                let mb: Vec<usize> = pb
                                    .iter()
                                    .filter_map(|&f| sym.mirror_face[f])
                                    .filter(|mf| j_set.contains(mf))
                                    .collect();
                                if !ma.is_empty()
                                    && !mb.is_empty()
                                    && ma.len() + mb.len() == evaluated[j].0.disk.global_faces.len()
                                {
                                    let depth_j = evaluated[j].1;
                                    split_count += 2;
                                    let split_ctx = if config.organic_mode { None } else { organic_ctx };
                                    for sub_disk in cut_group_to_disks_with_quad_loops(
                                        mesh, &pa, cut_costs, &empty_seeds, depth_i + 1, split_ctx, hard_crease_opt,
                                    )
                                    .into_iter()
                                    .chain(cut_group_to_disks_with_quad_loops(
                                        mesh, &pb, cut_costs, &empty_seeds, depth_i + 1, split_ctx, hard_crease_opt,
                                    )) {
                                        next_batch.push((sub_disk, depth_i + 1));
                                    }
                                    for sub_disk in cut_group_to_disks_with_quad_loops(
                                        mesh, &ma, cut_costs, &empty_seeds, depth_j + 1, split_ctx, hard_crease_opt,
                                    )
                                    .into_iter()
                                    .chain(cut_group_to_disks_with_quad_loops(
                                        mesh, &mb, cut_costs, &empty_seeds, depth_j + 1, split_ctx, hard_crease_opt,
                                    )) {
                                        next_batch.push((sub_disk, depth_j + 1));
                                    }
                                    handled[i] = true;
                                    handled[j] = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            handled[i] = true;
            if needs_split[i] {
                let split_opt = if config.organic_mode {
                    if let Some((qg, sym)) = organic_ctx {
                        split_distorted_chart_organic(
                            mesh,
                            &evaluated[i].0,
                            qg,
                            sym,
                            cut_costs,
                            config.min_island_faces,
                        )
                        .or_else(|| split_distorted_chart(mesh, &evaluated[i].0, cut_costs))
                    } else {
                        split_distorted_chart(mesh, &evaluated[i].0, cut_costs)
                    }
                } else {
                    split_distorted_chart(mesh, &evaluated[i].0, cut_costs)
                };
                if let Some((part_a, part_b)) = split_opt {
                    if !part_a.is_empty() && !part_b.is_empty() {
                        split_count += 1;
                        let split_ctx = if config.organic_mode { None } else { organic_ctx };
                        let disks_a = cut_group_to_disks_with_quad_loops(
                            mesh, &part_a, cut_costs, &empty_seeds, depth_i + 1, split_ctx, hard_crease_opt,
                        );
                        let disks_b = cut_group_to_disks_with_quad_loops(
                            mesh, &part_b, cut_costs, &empty_seeds, depth_i + 1, split_ctx, hard_crease_opt,
                        );
                        for sub_disk in disks_a.into_iter().chain(disks_b.into_iter()) {
                            next_batch.push((sub_disk, depth_i + 1));
                        }
                        continue;
                    }
                }
            }
            // Final bijectivity fallback if a boundary-intersecting chart reached max split depth.
            let final_chart = if has_defects_vec[i] {
                parameterize_single_disk_guarded_with_iters(&evaluated[i].0.disk, config.slim_iters)
            } else {
                evaluated[i].0.clone()
            };
            finished.push(final_chart);
        }
        batch = next_batch;
    }

    (finished, split_count)
}

pub fn parameterize_charts(
    mesh: &PreparedMesh,
    initial_disks: Vec<ChartDisk>,
    edge_vis: &[f64],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> ParameterizeOutcome {
    let quad_storage = if config.organic_mode || config.use_quad_loops {
        Some((
            QuadLoopGraph::build_with_turn_penalty(mesh, config.quad_loop_turn_penalty),
            XSymmetryMap::build(mesh, config.symmetry_x),
        ))
    } else {
        None
    };
    let quad_ctx = quad_storage
        .as_ref()
        .map(|(qg, sym)| (qg, sym));

    let (mut finished, mut split_count) =
        run_slim_and_bisection(mesh, initial_disks, cut_costs, config, 0, quad_ctx);

    let hard_crease_opt = if !config.organic_mode && config.use_quad_loops {
        Some(config.hard_crease_deg)
    } else {
        None
    };
    let cup_slits_cut = if config.organic_mode {
        0
    } else {
        try_unroll_tubular_cups(mesh, &mut finished, cut_costs, config, quad_ctx, hard_crease_opt)
    };

    let pre_merge_chart_count = finished.len();
    let absorbed_chart_count = if config.force_split_to_target {
        0
    } else {
        absorb_small_charts(mesh, &mut finished, cut_costs, config)
    };

    let mut face_chart = vec![usize::MAX; mesh.faces.len()];
    for (cid, chart) in finished.iter().enumerate() {
        for &fid in &chart.disk.global_faces {
            face_chart[fid] = cid;
        }
    }
    let (_, post_slim_mean_turn_deg, post_slim_sharp_turn_pct) =
        measure_seam_jaggedness(mesh, &face_chart);

    let (chains_straightened, modified_charts) = straighten_chart_seams_with_organic(
        mesh,
        &mut face_chart,
        cut_costs,
        config,
        quad_ctx,
    );

    if !modified_charts.is_empty() {
        let mut modified_faces: HashMap<usize, Vec<usize>> = HashMap::default();
        for &cid in &modified_charts {
            modified_faces.insert(cid, Vec::new());
        }
        for (fid, &cid) in face_chart.iter().enumerate() {
            if let Some(list) = modified_faces.get_mut(&cid) {
                list.push(fid);
            }
        }

        let empty_seeds = HashSet::default();
        let mut replacement_disks: Vec<(usize, Vec<ChartDisk>)> = Vec::new();
        let mut mod_list: Vec<usize> = modified_charts.iter().copied().collect();
        mod_list.sort_unstable();
        for cid in mod_list {
            let faces = &modified_faces[&cid];
            if faces.is_empty() {
                replacement_disks.push((cid, Vec::new()));
            } else if config.organic_mode {
                if let Some((qg, sym)) = quad_ctx {
                    let (disks, _) =
                        open_organic_region_to_disks(mesh, faces, qg, sym, edge_vis, cut_costs, 0);
                    replacement_disks.push((cid, disks));
                } else {
                    replacement_disks.push((cid, cut_group_to_disks(mesh, faces, cut_costs, 0)));
                }
            } else if config.use_quad_loops {
                let disks = cut_group_to_disks_with_quad_loops(
                    mesh,
                    faces,
                    cut_costs,
                    &empty_seeds,
                    0,
                    quad_ctx,
                    hard_crease_opt,
                );
                replacement_disks.push((cid, disks));
            } else {
                let disks = cut_group_to_disks(mesh, faces, cut_costs, 0);
                replacement_disks.push((cid, disks));
            }
        }

        let mut keep_orig = vec![true; finished.len()];
        let mut batch_disks = Vec::new();
        for (cid, disks) in replacement_disks {
            keep_orig[cid] = false;
            batch_disks.extend(disks);
        }

        let (mut reflat_charts, extra_splits) =
            run_slim_and_bisection(mesh, batch_disks, cut_costs, config, 1, quad_ctx);
        split_count += extra_splits;

        let commit_reflat = if config.organic_mode {
            true
        } else {
            let orig_defects = modified_charts
                .iter()
                .filter(|&&cid| finished[cid].has_defects)
                .count();
            let new_defects = reflat_charts
                .iter()
                .filter(|c| {
                    c.has_defects
                        && !(config.straighten_strips
                            && rectify_quad_grid_chart(
                                mesh,
                                c,
                                config.straighten_tolerance,
                                config.use_quad_loops && !config.organic_mode,
                            )
                            .is_some())
                })
                .count();
            extra_splits == 0
                && reflat_charts.len() <= modified_charts.len()
                && new_defects <= orig_defects
        };
        if commit_reflat {
            let mut next_finished = Vec::with_capacity(finished.len() + reflat_charts.len());
            for (cid, chart) in finished.into_iter().enumerate() {
                if keep_orig[cid] {
                    next_finished.push(chart);
                }
            }
            next_finished.append(&mut reflat_charts);
            finished = next_finished;
        }
    }

    let post_min_absorbed = enforce_min_island_faces(mesh, &mut finished, cut_costs, config);
    let coaxial_merged = if !config.coaxial_tube_merge {
        0
    } else if config.organic_mode {
        if let Some((qg, sym)) = quad_ctx {
            merge_coaxial_tube_charts(
                mesh,
                &mut finished,
                qg,
                sym,
                edge_vis,
                cut_costs,
                config,
                None,
                true,
            )
        } else {
            0
        }
    } else if config.use_quad_loops {
        if let Some((qg, sym)) = quad_ctx {
            merge_coaxial_tube_charts(
                mesh,
                &mut finished,
                qg,
                sym,
                edge_vis,
                cut_costs,
                config,
                Some(config.hard_crease_deg),
                false,
            )
        } else {
            0
        }
    } else {
        0
    };
    let target_merged = if !config.organic_mode || config.target_islands >= 1 {
        merge_charts_by_target_and_join(mesh, &mut finished, cut_costs, config)
    } else {
        0
    };
    if config.force_split_to_target && config.target_islands >= 2 {
        split_count += split_charts_to_target(
            mesh,
            &mut finished,
            cut_costs,
            config,
            quad_ctx,
            hard_crease_opt,
        );
    }

    let mut final_face_chart = vec![usize::MAX; mesh.faces.len()];
    for (cid, chart) in finished.iter().enumerate() {
        for &fid in &chart.disk.global_faces {
            final_face_chart[fid] = cid;
        }
    }
    let (_, final_mean_turn_deg, final_sharp_turn_pct) =
        measure_seam_jaggedness(mesh, &final_face_chart);

    if config.use_quad_loops && !config.organic_mode && config.straighten_strips {
        split_oversized_thin_ribbons(mesh, &mut finished, cut_costs, config);
    }

    let rectified_chart_count = if config.straighten_strips {
        rectify_quad_grids(
            mesh,
            &mut finished,
            config.straighten_tolerance,
            config.use_quad_loops && !config.organic_mode,
        )
    } else {
        0
    };

    if config.orient_uvs {
        orient_charts_up(&mut finished);
    }

    let (pct_over_1_5x, max_stretch) = compute_distortion_telemetry(&finished);

    ParameterizeOutcome {
        charts: finished,
        split_count,
        pre_merge_chart_count,
        absorbed_chart_count: absorbed_chart_count + post_min_absorbed + coaxial_merged + target_merged,
        post_slim_mean_turn_deg,
        post_slim_sharp_turn_pct,
        final_mean_turn_deg,
        final_sharp_turn_pct,
        chains_straightened,
        rectified_chart_count,
        cup_slits_cut,
        pct_over_1_5x,
        max_stretch,
    }
}

/// Detects disk charts that remain wound ~360 deg around an axis or suffer strong radial/polar
/// compression from SLIM, cuts a clean meridian slit from boundary to apex, and re-flattens if
/// doing so resolves defects and lowers Symmetric Dirichlet stretch by at least 10%.
fn try_unroll_tubular_cups(
    mesh: &PreparedMesh,
    charts: &mut [ParameterizedChart],
    cut_costs: &[f64],
    config: &UnwrapConfig,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_deg: Option<f64>,
) -> usize {
    let mut slit_count = 0usize;

    for chart in charts.iter_mut() {
        if chart.disk.local_faces.len() < 24 || chart.sym_dirichlet_mean < 2.35 {
            continue;
        }

        let tub_opt = analyze_tubular_axis(mesh, &chart.disk.global_faces);
        let cond_tubular = tub_opt.is_some_and(|t| {
            t.evals[1] >= 0.25
                && t.evals[2] >= 0.25
                && t.evals[0] <= 0.30
                && t.wall_area_frac >= 0.45
                && t.wrap_frac >= 0.75
                && t.height_to_radius >= 0.60
        });

        let cond_polar = if chart.sym_dirichlet_mean >= 2.5 {
            has_polar_scale_ratio(mesh, chart, 1.8)
        } else {
            false
        };

        if !(cond_tubular || cond_polar) {
            continue;
        }

        let Some(slit_disk) = cut_cup_disk_along_meridian_with_quad_loops(
            mesh,
            &chart.disk,
            cut_costs,
            tub_opt.map(|t| t.axis),
            quad_ctx,
            hard_crease_deg,
        ) else {
            continue;
        };

        let mut slit_chart = parameterize_single_disk_with_iters(&slit_disk, config.slim_iters);
        if slit_chart.has_defects {
            let guarded =
                parameterize_single_disk_guarded_with_iters(&slit_disk, config.slim_iters);
            if !guarded.has_defects {
                slit_chart = guarded;
            }
        }

        if !slit_chart.has_defects && slit_chart.sym_dirichlet_mean < chart.sym_dirichlet_mean * 0.90 {
            *chart = slit_chart;
            slit_count += 1;
        }
    }

    slit_count
}

fn has_polar_scale_ratio(mesh: &PreparedMesh, chart: &ParameterizedChart, min_ratio: f64) -> bool {
    let vert_count = chart.disk.local_positions.len();
    if vert_count < 8 || chart.disk.boundary_loop.len() < 3 {
        return false;
    }

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::default();
    let mut edge_global_id: HashMap<(usize, usize), usize> = HashMap::default();
    for (local_f, tri) in chart.disk.local_faces.iter().enumerate() {
        let global_f = chart.disk.global_faces[local_f];
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            *edge_counts.entry(key).or_default() += 1;
            edge_global_id.insert(key, mesh.face_edge_indices[global_f][corner]);
        }
    }

    let mut vert_adj: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for (&(va, vb), &eid) in &edge_global_id {
        if !mesh.edges[eid].is_locked_interior {
            vert_adj[va].push(vb);
            vert_adj[vb].push(va);
        }
    }

    let mut hop_dist = vec![usize::MAX; vert_count];
    let mut q = VecDeque::new();
    for &bv in &chart.disk.boundary_loop {
        if bv < vert_count {
            hop_dist[bv] = 0;
            q.push_back(bv);
        }
    }
    let mut max_hop = 0usize;
    while let Some(v) = q.pop_front() {
        let d = hop_dist[v];
        max_hop = max_hop.max(d);
        for &nbr in &vert_adj[v] {
            if hop_dist[nbr] == usize::MAX {
                hop_dist[nbr] = d + 1;
                q.push_back(nbr);
            }
        }
    }
    if max_hop < 3 {
        return false;
    }

    let inner_thresh = max_hop / 2;
    let mut outer_scales = Vec::new();
    let mut inner_scales = Vec::new();
    for (&(va, vb), &count) in &edge_counts {
        let len3 = norm_sq3(sub3(
            chart.disk.local_positions[vb],
            chart.disk.local_positions[va],
        ))
        .sqrt();
        if len3 <= 1e-12 {
            continue;
        }
        let du = chart.uvs[vb][0] - chart.uvs[va][0];
        let dv = chart.uvs[vb][1] - chart.uvs[va][1];
        let len2 = (du * du + dv * dv).sqrt();
        let scale = len2 / len3;
        if count == 1 {
            outer_scales.push(scale);
        } else if hop_dist[va] != usize::MAX
            && hop_dist[vb] != usize::MAX
            && hop_dist[va] >= inner_thresh
            && hop_dist[vb] >= inner_thresh
        {
            inner_scales.push(scale);
        }
    }

    if outer_scales.is_empty() || inner_scales.is_empty() {
        return false;
    }
    outer_scales.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    inner_scales.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let outer_med = outer_scales[outer_scales.len() / 2];
    let inner_med = inner_scales[inner_scales.len() / 2];
    inner_med > 1e-12 && (outer_med / inner_med) >= min_ratio
}

fn absorb_small_charts(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> usize {
    if charts.len() < 2 {
        return 0;
    }

    let total_mesh_area: f64 = charts.iter().map(|c| c.area_3d).sum();
    if total_mesh_area <= 1e-12 {
        return 0;
    }

    let count_chart_polys = |global_faces: &[usize]| -> usize {
        let mut seen: HashSet<u32> = HashSet::with_capacity_and_hasher(global_faces.len(), Default::default());
        for &fid in global_faces {
            seen.insert(mesh.face_groups[fid]);
        }
        seen.len()
    };

    let mut active: Vec<bool> = vec![true; charts.len()];
    let mut face_to_chart: Vec<usize> = vec![usize::MAX; mesh.faces.len()];
    let mut poly_counts: Vec<usize> = Vec::with_capacity(charts.len());
    for (cid, chart) in charts.iter().enumerate() {
        for &fid in &chart.disk.global_faces {
            face_to_chart[fid] = cid;
        }
        poly_counts.push(count_chart_polys(&chart.disk.global_faces));
    }

    let merge_ceiling = config.max_merge_stretch.clamp(1.5, 12.0);
    let merge_scale = merge_ceiling / 3.8;
    let (base_mean_eff, base_p95_eff) = effective_sd_limits(config);
    let (sd_mean_eff, sd_p95_eff) = match config.seam_bias {
        0 => ((base_mean_eff.min(2.8)) * merge_scale, (base_p95_eff.min(4.2)) * merge_scale),
        2 => ((base_mean_eff.max(5.2)) * merge_scale, (base_p95_eff.max(8.0)) * merge_scale),
        _ => (merge_ceiling, 5.5 * merge_scale),
    };
    let mut total_absorbed = 0usize;
    let max_sd_mean = sd_mean_eff.max(4.0);
    let max_sd_p95 = sd_p95_eff.max(6.0);

    for _pass in 0..3 {
        let mut small_cids: Vec<(usize, u64, usize, usize)> = Vec::new();
        for cid in 0..charts.len() {
            if !active[cid] {
                continue;
            }
            let pcount = poly_counts[cid];
            let area = charts[cid].area_3d;
            let is_small = pcount < 8 || (area < 0.01 * total_mesh_area && pcount < 32);
            if is_small {
                let first_f = charts[cid].disk.global_faces.iter().copied().min().unwrap_or(0);
                small_cids.push((pcount, (area * 1e9).round() as u64, first_f, cid));
            }
        }
        if small_cids.is_empty() {
            break;
        }
        small_cids.sort_unstable();

        let mut merged_in_pass = 0usize;
        for &(_, _, _, cid) in &small_cids {
            if !active[cid] {
                continue;
            }

            // Accumulate (shared_length, weighted_dihedral_sum) to every valid neighbor chart.
            let mut nbr_stats: HashMap<usize, (f64, f64)> = HashMap::default();
            for &fid in &charts[cid].disk.global_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[fid][corner];
                    let edge = &mesh.edges[eid];
                    if edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
                        continue;
                    }
                    let Some(nbr_f) = mesh.face_neighbors[fid][corner] else {
                        continue;
                    };
                    let nbr_cid = face_to_chart[nbr_f];
                    if nbr_cid == cid
                        || nbr_cid == usize::MAX
                        || !active[nbr_cid]
                        || poly_counts[nbr_cid] < poly_counts[cid]
                    {
                        continue;
                    }
                    let elen = edge.length.max(1e-8);
                    let dih = edge.signed_dihedral_deg.abs();
                    let entry = nbr_stats.entry(nbr_cid).or_insert((0.0, 0.0));
                    entry.0 += elen;
                    entry.1 += elen * dih;
                }
            }
            if nbr_stats.is_empty() {
                continue;
            }

            let mut candidates: Vec<(f64, f64, usize)> = nbr_stats
                .into_iter()
                .map(|(nbr_cid, (shared_len, w_dih))| {
                    let avg_dih = w_dih / shared_len.max(1e-12);
                    let score = shared_len / (1.0 + (avg_dih / 35.0).powi(2));
                    (score, avg_dih, nbr_cid)
                })
                .collect();
            candidates.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.2.cmp(&b.2))
            });

            for &(_, avg_dih, nbr_cid) in candidates.iter().take(3) {
                if avg_dih >= config.hard_crease_deg.min(45.0) {
                    continue;
                }
                let merged_len =
                    charts[nbr_cid].disk.global_faces.len() + charts[cid].disk.global_faces.len();
                if merged_len > 2500 && avg_dih >= 45.0 {
                    continue;
                }

                let mut merged_faces = Vec::with_capacity(merged_len);
                merged_faces.extend_from_slice(&charts[nbr_cid].disk.global_faces);
                merged_faces.extend_from_slice(&charts[cid].disk.global_faces);

                let disks = cut_group_to_disks(mesh, &merged_faces, cut_costs, 0);
                if disks.len() != 1 {
                    continue;
                }
                let mut param = parameterize_single_disk_with_iters(&disks[0], config.slim_iters);
                if param.has_defects {
                    let guarded =
                        parameterize_single_disk_guarded_with_iters(&disks[0], config.slim_iters);
                    if !guarded.has_defects {
                        param = guarded;
                    }
                }
                let a_area = charts[nbr_cid].area_3d.max(1e-12);
                let b_area = charts[cid].area_3d.max(1e-12);
                let combined_prev_sd = (a_area * charts[nbr_cid].sym_dirichlet_mean
                    + b_area * charts[cid].sym_dirichlet_mean)
                    / (a_area + b_area);

                if !param.has_defects
                    && param.sym_dirichlet_mean <= max_sd_mean
                    && param.sym_dirichlet_p95 <= max_sd_p95
                    && param.sym_dirichlet_mean <= combined_prev_sd * 1.25 + 0.15
                {
                    for &fid in &charts[cid].disk.global_faces {
                        face_to_chart[fid] = nbr_cid;
                    }
                    charts[nbr_cid] = param;
                    poly_counts[nbr_cid] = count_chart_polys(&charts[nbr_cid].disk.global_faces);
                    active[cid] = false;
                    total_absorbed += 1;
                    merged_in_pass += 1;
                    break;
                }
            }
        }
        if merged_in_pass == 0 {
            break;
        }
    }

    if total_absorbed > 0 {
        let mut compacted = Vec::with_capacity(charts.len() - total_absorbed);
        for (idx, chart) in charts.drain(..).enumerate() {
            if active[idx] {
                compacted.push(chart);
            }
        }
        *charts = compacted;
    }
    total_absorbed
}

fn count_poly_groups(mesh: &PreparedMesh, global_faces: &[usize]) -> usize {
    let mut seen: HashSet<u32> =
        HashSet::with_capacity_and_hasher(global_faces.len(), Default::default());
    for &fid in global_faces {
        seen.insert(mesh.face_groups[fid]);
    }
    seen.len()
}

/// Total 3D perimeter around a chart's boundary loop.
fn chart_boundary_perimeter(chart: &ParameterizedChart) -> f64 {
    let bnd = &chart.disk.boundary_loop;
    if bnd.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f64;
    for k in 0..bnd.len() {
        let va = bnd[k];
        let vb = bnd[(k + 1) % bnd.len()];
        total += norm_sq3(sub3(
            chart.disk.local_positions[vb],
            chart.disk.local_positions[va],
        ))
        .sqrt();
    }
    total
}

/// Ratio of a chart's 3D area to its minimum-area 2D oriented bounding box area.
fn chart_obb_fill(chart: &ParameterizedChart) -> f64 {
    let (_, w, h) = crate::pack::min_area_box_stats(&chart.uvs);
    (chart.area_3d / (w * h).max(1e-12)).clamp(0.0, 1.0)
}

/// Post-straightening hard minimum island size enforcement: absorbs any manifold-adjacent chart
/// with fewer than `config.min_island_faces` polygons into its best neighbor shell.
fn enforce_min_island_faces(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> usize {
    let min_polys = config.min_island_faces;
    if min_polys <= 1 || charts.len() < 2 {
        return 0;
    }

    let merge_ceiling = config.max_merge_stretch.clamp(1.5, 12.0);
    let merge_scale = merge_ceiling / 3.8;
    let (base_mean_eff, base_p95_eff) = effective_sd_limits(config);
    let (sd_mean_eff, sd_p95_eff) = match config.seam_bias {
        0 => ((base_mean_eff.min(2.8)) * merge_scale, (base_p95_eff.min(4.2)) * merge_scale),
        2 => ((base_mean_eff.max(5.2)) * merge_scale, (base_p95_eff.max(8.0)) * merge_scale),
        _ => (merge_ceiling, 5.5 * merge_scale),
    };
    let dih_cap = match config.seam_bias {
        0 => 65.0,
        2 => 105.0,
        _ => 82.0,
    };
    let max_sd_mean = sd_mean_eff * 1.45;
    let max_sd_p95 = sd_p95_eff * 1.60;
    let trial_iters = config.slim_iters.min(8);

    let mut active = vec![true; charts.len()];
    let mut modified = vec![false; charts.len()];
    let mut face_to_chart = vec![usize::MAX; mesh.faces.len()];
    let mut poly_counts = Vec::with_capacity(charts.len());
    for (cid, chart) in charts.iter().enumerate() {
        for &fid in &chart.disk.global_faces {
            face_to_chart[fid] = cid;
        }
        poly_counts.push(count_poly_groups(mesh, &chart.disk.global_faces));
    }

    let mut total_absorbed = 0usize;
    for _pass in 0..4 {
        let mut small_cids: Vec<(usize, u64, usize, usize)> = Vec::new();
        for cid in 0..charts.len() {
            if !active[cid] || poly_counts[cid] >= min_polys {
                continue;
            }
            let first_f = charts[cid].disk.global_faces.iter().copied().min().unwrap_or(0);
            small_cids.push((
                poly_counts[cid],
                (charts[cid].area_3d * 1e9).round() as u64,
                first_f,
                cid,
            ));
        }
        if small_cids.is_empty() {
            break;
        }
        small_cids.sort_unstable();

        let mut merged_in_pass = 0usize;
        for &(_, _, _, cid) in &small_cids {
            if !active[cid] || poly_counts[cid] >= min_polys {
                continue;
            }
            let mut nbr_stats: HashMap<usize, (f64, f64)> = HashMap::default();
            for &fid in &charts[cid].disk.global_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[fid][corner];
                    let edge = &mesh.edges[eid];
                    if edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
                        continue;
                    }
                    let Some(nbr_f) = mesh.face_neighbors[fid][corner] else {
                        continue;
                    };
                    let nbr_cid = face_to_chart[nbr_f];
                    if nbr_cid == cid || nbr_cid == usize::MAX || !active[nbr_cid] {
                        continue;
                    }
                    let elen = edge.length.max(1e-8);
                    let dih = edge.signed_dihedral_deg.abs();
                    let entry = nbr_stats.entry(nbr_cid).or_insert((0.0, 0.0));
                    entry.0 += elen;
                    entry.1 += elen * dih;
                }
            }
            if nbr_stats.is_empty() {
                continue;
            }

            let mut candidates: Vec<(f64, f64, usize, usize)> = nbr_stats
                .into_iter()
                .map(|(nbr_cid, (shared_len, w_dih))| {
                    let avg_dih = w_dih / shared_len.max(1e-12);
                    let size_bonus = 1.0 + (poly_counts[nbr_cid].min(64) as f64) * 0.01;
                    let score = (shared_len * size_bonus) / (1.0 + (avg_dih / 45.0).powi(2));
                    (score, avg_dih, poly_counts[nbr_cid], nbr_cid)
                })
                .collect();
            candidates.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.3.cmp(&b.3))
            });

            for &(_, avg_dih, _, nbr_cid) in candidates.iter().take(4) {
                if !active[nbr_cid] || avg_dih > dih_cap {
                    continue;
                }
                let mut merged_faces = Vec::with_capacity(
                    charts[nbr_cid].disk.global_faces.len() + charts[cid].disk.global_faces.len(),
                );
                merged_faces.extend_from_slice(&charts[nbr_cid].disk.global_faces);
                merged_faces.extend_from_slice(&charts[cid].disk.global_faces);

                let disks = cut_group_to_disks(mesh, &merged_faces, cut_costs, 0);
                if disks.len() != 1 {
                    continue;
                }
                let mut param = parameterize_single_disk_with_iters(&disks[0], trial_iters);
                if param.has_defects {
                    let guarded = parameterize_single_disk_guarded_with_iters(&disks[0], trial_iters);
                    if !guarded.has_defects {
                        param = guarded;
                    }
                }
                if !param.has_defects
                    && param.sym_dirichlet_mean <= max_sd_mean
                    && param.sym_dirichlet_p95 <= max_sd_p95
                {
                    for &fid in &charts[cid].disk.global_faces {
                        face_to_chart[fid] = nbr_cid;
                    }
                    charts[nbr_cid] = param;
                    poly_counts[nbr_cid] = count_poly_groups(mesh, &charts[nbr_cid].disk.global_faces);
                    modified[nbr_cid] = true;
                    active[cid] = false;
                    total_absorbed += 1;
                    merged_in_pass += 1;
                    break;
                }
            }
        }
        if merged_in_pass == 0 {
            break;
        }
    }

    if total_absorbed > 0 {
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
        let mut compacted = Vec::with_capacity(charts.len() - total_absorbed);
        for (idx, chart) in charts.drain(..).enumerate() {
            if active[idx] {
                compacted.push(chart);
            }
        }
        *charts = compacted;
    }
    total_absorbed
}

/// Iteratively merges lowest-cost adjacent chart pairs within each connected manifold component
/// to approach `config.target_islands` (when `>= 1`) or apply `config.join_islands` low-stretch merging.
fn merge_charts_by_target_and_join(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> usize {
    let join = config.join_islands.clamp(0.0, 1.0);
    if charts.len() < 2 || (config.target_islands == 0 && join <= 1e-4) {
        return 0;
    }

    let face_count = mesh.faces.len();
    let mut face_comp = vec![usize::MAX; face_count];
    let mut comp_count = 0usize;
    let mut q = VecDeque::new();
    for seed in 0..face_count {
        if face_comp[seed] != usize::MAX {
            continue;
        }
        let cid = comp_count;
        comp_count += 1;
        face_comp[seed] = cid;
        q.push_back(seed);
        while let Some(f) = q.pop_front() {
            for corner in 0..3 {
                if let Some(nbr) = mesh.face_neighbors[f][corner] {
                    if face_comp[nbr] == usize::MAX {
                        face_comp[nbr] = cid;
                        q.push_back(nbr);
                    }
                }
            }
        }
    }

    let mut perims: Vec<f64> = charts.iter().map(chart_boundary_perimeter).collect();
    let mut obb_fills: Vec<f64> = charts.iter().map(chart_obb_fill).collect();
    let mut modified = vec![false; charts.len()];
    let mut active = vec![true; charts.len()];
    let mut face_to_chart = vec![usize::MAX; face_count];
    let mut chart_comp = vec![0usize; charts.len()];
    let mut comp_chart_counts = vec![0usize; comp_count];
    for (cid, chart) in charts.iter().enumerate() {
        let first_f = chart.disk.global_faces[0];
        let mc = face_comp[first_f];
        chart_comp[cid] = mc;
        comp_chart_counts[mc] += 1;
        for &fid in &chart.disk.global_faces {
            face_to_chart[fid] = cid;
        }
    }

    let merge_ceiling = config.max_merge_stretch.clamp(1.5, 12.0);
    let merge_scale = merge_ceiling / 3.8;
    let (base_mean_eff, base_p95_eff) = effective_sd_limits(config);
    let (sd_mean_eff, sd_p95_eff) = match config.seam_bias {
        0 => ((base_mean_eff.min(2.8)) * merge_scale, (base_p95_eff.min(4.2)) * merge_scale),
        2 => ((base_mean_eff.max(5.2)) * merge_scale, (base_p95_eff.max(8.0)) * merge_scale),
        _ => (merge_ceiling, 5.5 * merge_scale),
    };
    let join_bias_mult = match config.seam_bias {
        0 => 0.6,
        2 => 2.2,
        _ => 1.0,
    };
    let dih_join_limit = match config.seam_bias {
        0 => 16.0 + 18.0 * join,
        2 => 42.0 + 24.0 * join,
        _ => 24.0 + 20.0 * join,
    };

    let trial_iters = config.slim_iters.min(8);
    let max_trials = if config.target_islands >= 1 { 320 } else { 180 };
    let mut trials_used = 0usize;
    let mut rejected_pairs: HashSet<(usize, usize)> = HashSet::default();
    let mut total_merged = 0usize;

    loop {
        if trials_used >= max_trials {
            break;
        }
        let mut pair_stats: HashMap<(usize, usize), (f64, f64)> = HashMap::default();
        for edge in &mesh.edges {
            if edge.is_boundary || edge.is_non_manifold || edge.is_forced_seam {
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
            if chart_comp[c0] != chart_comp[c1] {
                continue;
            }
            let key = if c0 < c1 { (c0, c1) } else { (c1, c0) };
            if rejected_pairs.contains(&key) {
                continue;
            }
            let elen = edge.length.max(1e-8);
            let dih = edge.signed_dihedral_deg.abs();
            let entry = pair_stats.entry(key).or_insert((0.0, 0.0));
            entry.0 += elen;
            entry.1 += elen * dih;
        }

        if pair_stats.is_empty() {
            break;
        }

        let mut candidates: Vec<(f64, bool, f64, (usize, usize))> = Vec::new();
        for (pair, (shared_len, w_dih)) in pair_stats {
            let avg_dih = w_dih / shared_len.max(1e-12);
            let mc = chart_comp[pair.0];
            let over_target = config.target_islands >= 1 && comp_chart_counts[mc] > config.target_islands;
            let smaller_perim = perims[pair.0].min(perims[pair.1]).max(1e-8);
            let shared_ratio = shared_len / smaller_perim;
            if !over_target && (join <= 1e-4 || avg_dih > dih_join_limit || shared_ratio < 0.24) {
                continue;
            }
            let cost = (1.0 + (avg_dih / 35.0).powi(2)) / (shared_len.max(1e-8) * (0.25 + shared_ratio));
            candidates.push((cost, over_target, avg_dih, pair));
        }

        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut merged_any = false;
        let max_attempts = candidates.len().min(24);
        for &(_, over_target, _, pair) in candidates.iter().take(max_attempts) {
            if trials_used >= max_trials {
                break;
            }
            let (keep_cid, drop_cid) = if charts[pair.0].area_3d >= charts[pair.1].area_3d {
                (pair.0, pair.1)
            } else {
                (pair.1, pair.0)
            };
            if !active[keep_cid] || !active[drop_cid] {
                continue;
            }

            let mut merged_faces = Vec::with_capacity(
                charts[keep_cid].disk.global_faces.len() + charts[drop_cid].disk.global_faces.len(),
            );
            merged_faces.extend_from_slice(&charts[keep_cid].disk.global_faces);
            merged_faces.extend_from_slice(&charts[drop_cid].disk.global_faces);

            let disks = cut_group_to_disks(mesh, &merged_faces, cut_costs, 0);
            if disks.len() != 1 {
                rejected_pairs.insert(pair);
                continue;
            }

            trials_used += 1;
            let mut param = parameterize_single_disk_with_iters(&disks[0], trial_iters);
            if param.has_defects {
                let guarded =
                    parameterize_single_disk_guarded_with_iters(&disks[0], trial_iters);
                if !guarded.has_defects {
                    param = guarded;
                }
            }

            let a_area = charts[keep_cid].area_3d.max(1e-12);
            let b_area = charts[drop_cid].area_3d.max(1e-12);
            let combined_prev_sd = (a_area * charts[keep_cid].sym_dirichlet_mean
                + b_area * charts[drop_cid].sym_dirichlet_mean)
                / (a_area + b_area);
            let combined_prev_p95 = (a_area * charts[keep_cid].sym_dirichlet_p95
                + b_area * charts[drop_cid].sym_dirichlet_p95)
                / (a_area + b_area);
            let merged_fill = chart_obb_fill(&param);
            let min_prev_fill = obb_fills[keep_cid].min(obb_fills[drop_cid]);

            let acceptable = if over_target {
                !param.has_defects
                    && param.sym_dirichlet_mean <= sd_mean_eff * 1.40
                    && param.sym_dirichlet_p95 <= sd_p95_eff * 1.60
            } else {
                let sd_delta_allow = 0.08 * join * join_bias_mult;
                let p95_delta_allow = 0.25 * join * join_bias_mult;
                !param.has_defects
                    && param.sym_dirichlet_mean <= sd_mean_eff
                    && param.sym_dirichlet_p95 <= sd_p95_eff
                    && param.sym_dirichlet_mean <= combined_prev_sd + sd_delta_allow
                    && param.sym_dirichlet_p95 <= combined_prev_p95 + p95_delta_allow
                    && merged_fill >= (min_prev_fill - 0.08).max(0.42)
            };

            if acceptable {
                for &fid in &charts[drop_cid].disk.global_faces {
                    face_to_chart[fid] = keep_cid;
                }
                charts[keep_cid] = param;
                perims[keep_cid] = chart_boundary_perimeter(&charts[keep_cid]);
                obb_fills[keep_cid] = merged_fill;
                modified[keep_cid] = true;
                active[drop_cid] = false;
                comp_chart_counts[chart_comp[keep_cid]] -= 1;
                let drop_keep_pairs = b_area >= 0.15 * a_area;
                rejected_pairs.retain(|&(x, y)| {
                    x != drop_cid
                        && y != drop_cid
                        && (!drop_keep_pairs || (x != keep_cid && y != keep_cid))
                });
                total_merged += 1;
                merged_any = true;
                break;
            } else {
                rejected_pairs.insert(pair);
            }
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

/// Rotates each chart in UV space so its area-weighted world-up (+Z, with +Y fallback for
/// horizontal surfaces) points along +V, and locks its packing angle.
pub(crate) fn orient_charts_up(charts: &mut [ParameterizedChart]) {
    for chart in charts.iter_mut() {
        let mut up_uv = [0.0f64; 2];
        let mut alt_uv = [0.0f64; 2];
        let mut total_area = 0.0f64;

        for &face in &chart.disk.local_faces {
            let p0 = chart.disk.local_positions[face[0]];
            let p1 = chart.disk.local_positions[face[1]];
            let p2 = chart.disk.local_positions[face[2]];
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            let len1 = norm_sq3(e1).sqrt();
            if len1 <= 1e-12 {
                continue;
            }
            let x_hat = [e1[0] / len1, e1[1] / len1, e1[2] / len1];
            let cross = cross3(e1, e2);
            let cross_len = norm_sq3(cross).sqrt();
            let area3 = 0.5 * cross_len;
            if area3 <= 1e-12 {
                continue;
            }
            let n_3d = [cross[0] / cross_len, cross[1] / cross_len, cross[2] / cross_len];
            let y_hat = cross3(n_3d, x_hat);

            let m00 = len1;
            let m01 = dot3(e2, x_hat);
            let m11 = dot3(e2, y_hat).abs().max(1e-12);
            let det = m00 * m11;
            let dm_inv = [[1.0 / m00, -m01 / det], [0.0, 1.0 / m11]];
            let frame = TriFrame {
                dm_inv,
                area_3d: area3,
                grad: [[0.0, 0.0]; 3],
            };
            let jac = compute_jacobian(&chart.uvs, &face, &frame);
            total_area += area3;

            let proj_z = [x_hat[2], y_hat[2]];
            up_uv[0] += area3 * (jac[0][0] * proj_z[0] + jac[0][1] * proj_z[1]);
            up_uv[1] += area3 * (jac[1][0] * proj_z[0] + jac[1][1] * proj_z[1]);

            let proj_y = [x_hat[1], y_hat[1]];
            alt_uv[0] += area3 * (jac[0][0] * proj_y[0] + jac[0][1] * proj_y[1]);
            alt_uv[1] += area3 * (jac[1][0] * proj_y[0] + jac[1][1] * proj_y[1]);
        }

        let up_mag = (up_uv[0] * up_uv[0] + up_uv[1] * up_uv[1]).sqrt();
        let chosen = if up_mag > 1e-4 * total_area.max(1e-12) {
            up_uv
        } else {
            let alt_mag = (alt_uv[0] * alt_uv[0] + alt_uv[1] * alt_uv[1]).sqrt();
            if alt_mag <= 1e-8 * total_area.max(1e-12) {
                continue;
            }
            alt_uv
        };

        let angle = chosen[0].atan2(chosen[1]);
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        for uv in &mut chart.uvs {
            let rx = uv[0] * cos_a - uv[1] * sin_a;
            let ry = uv[0] * sin_a + uv[1] * cos_a;
            *uv = [rx, ry];
        }
        chart.lock_orientation = true;
    }
}

pub(crate) fn compute_distortion_telemetry(charts: &[ParameterizedChart]) -> (f64, f64) {
    let mut area_over_1_5 = 0.0f64;
    let mut total_area = 0.0f64;
    let mut max_stretch = 1.0f64;

    for chart in charts {
        let frames = build_tri_frames(&chart.disk.local_positions, &chart.disk.local_faces);
        for (fi, face) in chart.disk.local_faces.iter().enumerate() {
            let area = frames[fi].area_3d;
            if area <= 1e-12 {
                continue;
            }
            let ([s1, s2], _) = triangle_svd_and_sd(&chart.uvs, face, &frames[fi]);
            let lin = s1.max(1.0 / s2.max(1e-10)).min(99.9);
            total_area += area;
            if lin > 1.5 {
                area_over_1_5 += area;
            }
            max_stretch = max_stretch.max(lin);
        }
    }

    let pct_over_1_5x = if total_area > 1e-12 {
        (100.0 * area_over_1_5 / total_area).clamp(0.0, 100.0)
    } else {
        0.0
    };
    (pct_over_1_5x, max_stretch)
}

pub fn charts_from_existing_uvs(
    mesh: &PreparedMesh,
    existing_face_uvs: &[[[f64; 2]; 3]],
    config: &UnwrapConfig,
) -> (Vec<ParameterizedChart>, f64, f64) {
    const UV_MATCH_EPS_SQ: f64 = 1e-8;
    let face_count = mesh.faces.len();
    let corner_count = face_count * 3;
    let mut uv_dsu_parent: Vec<usize> = (0..corner_count).collect();

    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };

    let mut face_visited = vec![false; face_count];
    let mut charts = Vec::new();
    let mut q = VecDeque::new();

    for seed in 0..face_count {
        if face_visited[seed] {
            continue;
        }
        face_visited[seed] = true;
        q.push_back(seed);
        let mut comp_faces = Vec::new();

        while let Some(fid) = q.pop_front() {
            comp_faces.push(fid);
            for corner in 0..3 {
                let Some(nbr) = mesh.face_neighbors[fid][corner] else {
                    continue;
                };
                let va = mesh.faces[fid][corner];
                let vb = mesh.faces[fid][(corner + 1) % 3];
                let ua = existing_face_uvs[fid][corner];
                let ub = existing_face_uvs[fid][(corner + 1) % 3];

                for n_corner in 0..3 {
                    let na = mesh.faces[nbr][n_corner];
                    let nb = mesh.faces[nbr][(n_corner + 1) % 3];
                    let n_ua = existing_face_uvs[nbr][n_corner];
                    let n_ub = existing_face_uvs[nbr][(n_corner + 1) % 3];
                    let matched = if na == va && nb == vb {
                        Some((n_corner, (n_corner + 1) % 3, n_ua, n_ub))
                    } else if na == vb && nb == va {
                        Some(((n_corner + 1) % 3, n_corner, n_ub, n_ua))
                    } else {
                        None
                    };
                    if let Some((nc_a, nc_b, m_ua, m_ub)) = matched {
                        let d2a = (ua[0] - m_ua[0]).powi(2) + (ua[1] - m_ua[1]).powi(2);
                        let d2b = (ub[0] - m_ub[0]).powi(2) + (ub[1] - m_ub[1]).powi(2);
                        if d2a <= UV_MATCH_EPS_SQ && d2b <= UV_MATCH_EPS_SQ {
                            let ra = find(&mut uv_dsu_parent, fid * 3 + corner);
                            let rna = find(&mut uv_dsu_parent, nbr * 3 + nc_a);
                            if ra != rna {
                                uv_dsu_parent[rna] = ra;
                            }
                            let rb = find(&mut uv_dsu_parent, fid * 3 + (corner + 1) % 3);
                            let rnb = find(&mut uv_dsu_parent, nbr * 3 + nc_b);
                            if rb != rnb {
                                uv_dsu_parent[rnb] = rb;
                            }
                            if !face_visited[nbr] {
                                face_visited[nbr] = true;
                                q.push_back(nbr);
                            }
                        }
                        break;
                    }
                }
            }
        }

        let mut root_to_local: HashMap<usize, usize> = HashMap::default();
        let mut local_positions = Vec::new();
        let mut local_to_global_vert = Vec::new();
        let mut local_uvs = Vec::new();
        let mut local_faces = Vec::with_capacity(comp_faces.len());

        for &fid in &comp_faces {
            let mut tri = [0usize; 3];
            for corner in 0..3 {
                let root = find(&mut uv_dsu_parent, fid * 3 + corner);
                let lv = if let Some(&existing) = root_to_local.get(&root) {
                    existing
                } else {
                    let nv = local_positions.len();
                    let gv = mesh.faces[fid][corner];
                    local_positions.push(mesh.positions[gv]);
                    local_to_global_vert.push(gv);
                    local_uvs.push(existing_face_uvs[fid][corner]);
                    root_to_local.insert(root, nv);
                    nv
                };
                tri[corner] = lv;
            }
            local_faces.push(tri);
        }

        let mut local_counts: HashMap<(usize, usize), usize> = HashMap::default();
        for tri in &local_faces {
            for c in 0..3 {
                let a = tri[c];
                let b = tri[(c + 1) % 3];
                let key = if a <= b { (a, b) } else { (b, a) };
                *local_counts.entry(key).or_default() += 1;
            }
        }
        let mut bnd_next: HashMap<usize, usize> = HashMap::default();
        for tri in &local_faces {
            for c in 0..3 {
                let a = tri[c];
                let b = tri[(c + 1) % 3];
                let key = if a <= b { (a, b) } else { (b, a) };
                if local_counts.get(&key).copied().unwrap_or(0) == 1 {
                    bnd_next.entry(a).or_insert(b);
                }
            }
        }
        let mut boundary_loop = Vec::new();
        if let Some(&start) = bnd_next.keys().min() {
            let mut cur = start;
            let mut seen = HashSet::default();
            while seen.insert(cur) {
                boundary_loop.push(cur);
                if let Some(&nxt) = bnd_next.get(&cur) {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }

        let disk = ChartDisk {
            global_faces: comp_faces,
            local_positions,
            local_faces,
            local_to_global_vert,
            boundary_loop,
            local_edge_cut_costs: HashMap::default(),
        };
        let frames = build_tri_frames(&disk.local_positions, &disk.local_faces);
        let total_3d_area: f64 = frames.iter().map(|f| f.area_3d).sum();

        // Preserve existing positive orientation or flip V if inverted globally.
        let signed_total: f64 = disk
            .local_faces
            .iter()
            .map(|&f| signed_uv_area(&local_uvs, f))
            .sum();
        if signed_total < 0.0 {
            for uv in &mut local_uvs {
                uv[1] = -uv[1];
            }
        }

        let mut chart = finalize_chart_metrics(&disk, local_uvs, &frames, total_3d_area);
        // Check if existing island edges are already axis-aligned in UV space.
        let mut aa_edges = 0usize;
        let mut total_edges = 0usize;
        for tri in &disk.local_faces {
            for c in 0..3 {
                let u0 = chart.uvs[tri[c]];
                let u1 = chart.uvs[tri[(c + 1) % 3]];
                let du = (u1[0] - u0[0]).abs();
                let dv = (u1[1] - u0[1]).abs();
                let len = (du * du + dv * dv).sqrt();
                if len > 1e-8 {
                    total_edges += 1;
                    if du.min(dv) <= 1e-3 * len {
                        aa_edges += 1;
                    }
                }
            }
        }
        if total_edges > 0 && aa_edges * 2 >= total_edges {
            chart.axis_aligned = true;
        }
        charts.push(chart);
    }

    if config.orient_uvs {
        orient_charts_up(&mut charts);
    }
    let (pct_over_1_5x, max_stretch) = compute_distortion_telemetry(&charts);
    (charts, pct_over_1_5x, max_stretch)
}

fn split_distorted_chart(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    cut_costs: &[f64],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let frames = build_tri_frames(&chart.disk.local_positions, &chart.disk.local_faces);
    let mut worst_face = 0usize;
    let mut worst_sd = -1.0f64;

    for (fi, face) in chart.disk.local_faces.iter().enumerate() {
        if frames[fi].area_3d <= 1e-12 {
            continue;
        }
        let (_, sd) = triangle_svd_and_sd(&chart.uvs, face, &frames[fi]);
        if sd > worst_sd {
            worst_sd = sd;
            worst_face = fi;
        }
    }

    let face_count = chart.disk.global_faces.len();
    let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(face_count, Default::default());
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        global_to_local.insert(global_f, local_f);
    }

    let mut dual_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); face_count];
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        for corner in 0..3 {
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = global_to_local.get(&neighbor) {
                    let eid = mesh.face_edge_indices[global_f][corner];
                    let dual_step_weight = cut_costs[eid].max(1e-6);
                    dual_adj[local_f].push((n_local, dual_step_weight));
                }
            }
        }
    }

    let dist_seed = dijkstra_faces(&dual_adj, &[worst_face]);
    let end_a = dist_seed
        .iter()
        .enumerate()
        .filter(|(_, &dist)| dist.is_finite())
        .max_by(|(_, a_dist), (_, b_dist)| a_dist.partial_cmp(b_dist).unwrap())
        .map(|(face_idx, _)| face_idx)
        .unwrap_or(worst_face);

    let dist_from_a = dijkstra_faces(&dual_adj, &[end_a]);
    let end_b = dist_from_a
        .iter()
        .enumerate()
        .filter(|(_, &dist)| dist.is_finite())
        .max_by(|(_, a_dist), (_, b_dist)| a_dist.partial_cmp(b_dist).unwrap())
        .map(|(face_idx, _)| face_idx)
        .unwrap_or((end_a + face_count / 2) % face_count);

    if end_b == end_a {
        return None;
    }
    let dist_from_b = dijkstra_faces(&dual_adj, &[end_b]);

    let mut poly_slot_map: HashMap<u32, usize> = HashMap::with_capacity_and_hasher(face_count, Default::default());
    let mut poly_members: Vec<Vec<usize>> = Vec::with_capacity(face_count);
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        let poly_id = mesh.face_groups[global_f];
        if let Some(&slot) = poly_slot_map.get(&poly_id) {
            poly_members[slot].push(local_f);
        } else {
            let slot = poly_members.len();
            poly_slot_map.insert(poly_id, slot);
            poly_members.push(vec![local_f]);
        }
    }
    if poly_members.len() < 2 {
        return None;
    }

    let mut poly_dists: Vec<(usize, f64, f64)> = Vec::with_capacity(poly_members.len());
    for (slot, members) in poly_members.iter().enumerate() {
        let count_f64 = members.len() as f64;
        let mean_da = members.iter().map(|&local_f| dist_from_a[local_f]).sum::<f64>() / count_f64;
        let mean_db = members.iter().map(|&local_f| dist_from_b[local_f]).sum::<f64>() / count_f64;
        poly_dists.push((slot, mean_da, mean_db));
    }

    let total_polys = poly_members.len();
    let mut assign_a = vec![false; total_polys];
    let mut count_a_faces = 0usize;
    for &(slot, mean_da, mean_db) in &poly_dists {
        if mean_da <= mean_db {
            assign_a[slot] = true;
            count_a_faces += poly_members[slot].len();
        }
    }

    // Balance guard: if Voronoi split is skewed (<20% on smaller side), shift the Voronoi
    // threshold (`mean_da - mean_db`) smoothly to the median without cutting across pockets.
    if count_a_faces.min(face_count - count_a_faces) < face_count / 5 {
        poly_dists.sort_by(|first, second| {
            (first.1 - first.2)
                .partial_cmp(&(second.1 - second.2))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        assign_a.fill(false);
        let half_faces = face_count / 2;
        count_a_faces = 0;
        for (poly_rank, &(slot, _, _)) in poly_dists.iter().enumerate() {
            if poly_rank == 0 || (count_a_faces < half_faces && poly_rank + 1 < total_polys) {
                assign_a[slot] = true;
                count_a_faces += poly_members[slot].len();
            }
        }
    }

    // Build polygon adjacency inside this chart and absorb any disconnected pockets
    // so a binary split produces two contiguous sub-charts instead of fragmenting.
    let mut poly_adj: Vec<Vec<usize>> = vec![Vec::new(); total_polys];
    for (_local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        let slot_a = poly_slot_map[&mesh.face_groups[global_f]];
        for corner in 0..3 {
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if global_to_local.contains_key(&neighbor) {
                    let slot_b = poly_slot_map[&mesh.face_groups[neighbor]];
                    if slot_a != slot_b && !poly_adj[slot_a].contains(&slot_b) {
                        poly_adj[slot_a].push(slot_b);
                    }
                }
            }
        }
    }

    let keep_largest_component = |assign: &mut [bool], target_val: bool| {
        let mut seen = vec![false; total_polys];
        let mut components: Vec<(usize, Vec<usize>)> = Vec::new();
        for start in 0..total_polys {
            if assign[start] != target_val || seen[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut face_sum = 0usize;
            let mut queue = VecDeque::new();
            seen[start] = true;
            queue.push_back(start);
            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                face_sum += poly_members[cur].len();
                for &nbr in &poly_adj[cur] {
                    if assign[nbr] == target_val && !seen[nbr] {
                        seen[nbr] = true;
                        queue.push_back(nbr);
                    }
                }
            }
            components.push((face_sum, comp));
        }
        if components.len() > 1 {
            components.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, comp) in components.into_iter().skip(1) {
                for slot in comp {
                    assign[slot] = !target_val;
                }
            }
        }
    };

    keep_largest_component(&mut assign_a, true);
    keep_largest_component(&mut assign_a, false);

    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    for (slot, members) in poly_members.iter().enumerate() {
        let target_vec = if assign_a[slot] { &mut part_a } else { &mut part_b };
        for &local_f in members {
            target_vec.push(chart.disk.global_faces[local_f]);
        }
    }

    if part_a.is_empty() || part_b.is_empty() {
        return None;
    }
    Some((part_a, part_b))
}

#[derive(Clone, Copy, PartialEq)]
struct FaceDistance {
    distance: f64,
    face: usize,
}

impl Eq for FaceDistance {}

impl Ord for FaceDistance {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reversed so `BinaryHeap` pops the nearest face first.
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.face.cmp(&self.face))
    }
}

impl PartialOrd for FaceDistance {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn dijkstra_faces(adj: &[Vec<(usize, f64)>], seeds: &[usize]) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; adj.len()];
    let mut heap = BinaryHeap::with_capacity(adj.len());
    for &seed in seeds {
        dist[seed] = 0.0;
        heap.push(FaceDistance { distance: 0.0, face: seed });
    }
    while let Some(FaceDistance { distance, face }) = heap.pop() {
        if distance > dist[face] {
            continue;
        }
        for &(next_face, weight) in &adj[face] {
            let candidate = distance + weight;
            if candidate < dist[next_face] {
                dist[next_face] = candidate;
                heap.push(FaceDistance { distance: candidate, face: next_face });
            }
        }
    }
    dist
}

pub fn parameterize_single_disk(disk: &ChartDisk) -> ParameterizedChart {
    parameterize_single_disk_inner(disk, false, 14)
}

pub(crate) fn parameterize_single_disk_with_iters(
    disk: &ChartDisk,
    slim_iters: usize,
) -> ParameterizedChart {
    parameterize_single_disk_inner(disk, false, slim_iters)
}

pub(crate) fn parameterize_single_disk_guarded_with_iters(
    disk: &ChartDisk,
    slim_iters: usize,
) -> ParameterizedChart {
    parameterize_single_disk_inner(disk, true, slim_iters)
}

fn parameterize_single_disk_inner(
    disk: &ChartDisk,
    guard_boundary: bool,
    slim_iters: usize,
) -> ParameterizedChart {
    let vert_count = disk.local_positions.len();
    let face_count = disk.local_faces.len();

    if face_count == 1 {
        let face = disk.local_faces[0];
        let p0 = disk.local_positions[face[0]];
        let p1 = disk.local_positions[face[1]];
        let p2 = disk.local_positions[face[2]];
        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let len1 = norm_sq3(e1).sqrt();
        let mut uvs = vec![[0.0, 0.0]; vert_count];
        if len1 > 1e-12 {
            let x_hat = [e1[0] / len1, e1[1] / len1, e1[2] / len1];
            let cross = cross3(e1, e2);
            let area2 = norm_sq3(cross).sqrt();
            let y2 = area2 / len1;
            let x2 = dot3(e2, x_hat);
            uvs[face[0]] = [0.0, 0.0];
            uvs[face[1]] = [len1, 0.0];
            uvs[face[2]] = [x2, y2.max(1e-6)];
        } else {
            uvs[face[0]] = [0.0, 0.0];
            uvs[face[1]] = [1e-4, 0.0];
            uvs[face[2]] = [0.0, 1e-4];
        }
        return ParameterizedChart {
            disk: disk.clone(),
            uvs,
            sym_dirichlet_mean: 2.0,
            sym_dirichlet_p95: 2.0,
            area_3d: 0.5 * norm_sq3(cross3(e1, e2)).sqrt(),
            has_defects: false,
            axis_aligned: false,
            lock_orientation: false,
        };
    }

    let frames = build_tri_frames(&disk.local_positions, &disk.local_faces);
    let total_3d_area: f64 = frames.iter().map(|frame| frame.area_3d).sum();

    let mut is_bnd_vert = vec![false; vert_count];
    for &bv in &disk.boundary_loop {
        is_bnd_vert[bv] = true;
    }
    let interior_count = is_bnd_vert.iter().filter(|&&flag| !flag).count();
    if interior_count == 0 && face_count <= 512 {
        if let Some(strip_uvs) = try_isometric_strip_unfold(disk, &frames) {
            return finalize_chart_metrics(disk, strip_uvs, &frames, total_3d_area);
        }
    }

    // Step 1: Jacobi-PCG Tutte convex-boundary warm-start (guaranteed flip-free disk embedding).
    let mut uvs = tutte_initialize_pcg(disk);

    // Ensure positive global 2D orientation.
    let total_signed: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face))
        .sum();
    if total_signed < 0.0 {
        for uv in &mut uvs {
            uv[1] = -uv[1];
        }
    }

    // Normalize Tutte scale to match 3D area before running Symmetric Dirichlet SLIM.
    let init_2d_area: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face).abs())
        .sum();
    if init_2d_area > 1e-14 && total_3d_area > 1e-14 {
        let scale = (total_3d_area / init_2d_area).sqrt();
        for uv in &mut uvs {
            uv[0] *= scale;
            uv[1] *= scale;
        }
    }

    // Step 2: Free-boundary SLIM (Rabinovich et al. 2017) with 2x2 Block-Jacobi PCG
    // and exact quadratic flip-free step-cap line search.
    let has_initial_flips = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .any(|(face, frame)| frame.area_3d > 1e-12 && signed_uv_area(&uvs, *face) <= 0.0);

    if !has_initial_flips && total_3d_area > 1e-12 {
        slim_optimize(disk, &frames, total_3d_area, &mut uvs, guard_boundary, slim_iters);
    }

    finalize_chart_metrics(disk, uvs, &frames, total_3d_area)
}

const NO_SLOT: usize = usize::MAX;

struct SlimPcgScratch {
    inv_diag: Vec<[[f64; 2]; 2]>,
    matrix_vec: Vec<[f64; 2]>,
    residual: Vec<[f64; 2]>,
    precond_vec: Vec<[f64; 2]>,
    direction_vec: Vec<[f64; 2]>,
    matrix_dir_vec: Vec<[f64; 2]>,
    solution: Vec<[f64; 2]>,
}

impl SlimPcgScratch {
    fn new(vert_count: usize) -> Self {
        Self {
            inv_diag: vec![[[0.0, 0.0], [0.0, 0.0]]; vert_count],
            matrix_vec: vec![[0.0, 0.0]; vert_count],
            residual: vec![[0.0, 0.0]; vert_count],
            precond_vec: vec![[0.0, 0.0]; vert_count],
            direction_vec: vec![[0.0, 0.0]; vert_count],
            matrix_dir_vec: vec![[0.0, 0.0]; vert_count],
            solution: vec![[0.0, 0.0]; vert_count],
        }
    }
}

fn slim_optimize(
    disk: &ChartDisk,
    frames: &[TriFrame],
    total_3d_area: f64,
    uvs: &mut Vec<[f64; 2]>,
    guard_boundary: bool,
    slim_iters: usize,
) {
    let vert_count = disk.local_positions.len();
    let valid_faces: Vec<usize> = (0..disk.local_faces.len())
        .filter(|&face_index| frames[face_index].area_3d > 1e-12)
        .collect();
    if valid_faces.is_empty() || vert_count < 3 {
        return;
    }

    let avg_area = total_3d_area / valid_faces.len() as f64;
    let reg = 1e-7 * avg_area;

    // Pre-build flat CSR off-diagonal slots once across all SLIM iterations.
    let mut neighbor_sets: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for &face_index in &valid_faces {
        let face = disk.local_faces[face_index];
        for corner_a in 0..3 {
            let vertex_a = face[corner_a];
            for corner_b in 0..3 {
                if corner_a == corner_b {
                    continue;
                }
                let vertex_b = face[corner_b];
                if vertex_a != 0 && vertex_b != 0 && !neighbor_sets[vertex_a].contains(&vertex_b) {
                    neighbor_sets[vertex_a].push(vertex_b);
                }
            }
        }
    }

    let mut row_offsets = Vec::with_capacity(vert_count + 1);
    let mut total_off_slots = 0usize;
    row_offsets.push(0usize);
    for neighbors in &mut neighbor_sets {
        neighbors.sort_unstable();
        total_off_slots += neighbors.len();
        row_offsets.push(total_off_slots);
    }
    let mut col_indices = Vec::with_capacity(total_off_slots);
    for neighbors in &neighbor_sets {
        col_indices.extend_from_slice(neighbors);
    }
    drop(neighbor_sets);

    // Where each off-diagonal block of a face lands in `off_blocks`, resolved once instead of
    // with a binary search per corner pair on every SLIM iteration.
    let mut face_off_slots: Vec<[[usize; 3]; 3]> = Vec::with_capacity(valid_faces.len());
    for &face_index in &valid_faces {
        let face = disk.local_faces[face_index];
        let mut slots = [[NO_SLOT; 3]; 3];
        for corner_first in 0..3 {
            let vert_first = face[corner_first];
            if vert_first == 0 {
                continue;
            }
            let row_start = row_offsets[vert_first];
            let row_cols = &col_indices[row_start..row_offsets[vert_first + 1]];
            for corner_second in 0..3 {
                let vert_second = face[corner_second];
                if vert_second == vert_first || vert_second == 0 {
                    continue;
                }
                if let Ok(slot) = row_cols.binary_search(&vert_second) {
                    slots[corner_first][corner_second] = row_start + slot;
                }
            }
        }
        face_off_slots.push(slots);
    }

    let mut diag_blocks = vec![[[0.0, 0.0], [0.0, 0.0]]; vert_count];
    let mut off_blocks = vec![[[0.0, 0.0], [0.0, 0.0]]; total_off_slots];
    let mut rhs = vec![[0.0, 0.0]; vert_count];
    let mut delta = vec![[0.0, 0.0]; vert_count];
    let mut candidate = vec![[0.0, 0.0]; vert_count];
    let mut scratch = SlimPcgScratch::new(vert_count);

    let mut current_energy = total_sd_energy(uvs, &disk.local_faces, frames, &valid_faces);

    for _slim_iter in 0..slim_iters.max(1) {
        diag_blocks.fill([[reg, 0.0], [0.0, reg]]);
        diag_blocks[0] = [[1.0, 0.0], [0.0, 1.0]];
        off_blocks.fill([[0.0, 0.0], [0.0, 0.0]]);
        rhs[0] = uvs[0];

        // Proximal term pulls slightly toward previous solution for strict SPD conditioning.
        for vert_i in 1..vert_count {
            rhs[vert_i][0] = reg * uvs[vert_i][0];
            rhs[vert_i][1] = reg * uvs[vert_i][1];
        }

        for (&face_index, off_slots) in valid_faces.iter().zip(face_off_slots.iter()) {
            let face = disk.local_faces[face_index];
            let frame = &frames[face_index];
            let jac = compute_jacobian(uvs, &face, frame);
            let (rot, weight_mat) = slim_local_step(jac);
            let area = frame.area_3d;

            for corner_first in 0..3 {
                let vert_first = face[corner_first];
                if vert_first == 0 {
                    continue;
                }
                let grad_first = frame.grad[corner_first];
                let rot_grad = [
                    rot[0][0] * grad_first[0] + rot[0][1] * grad_first[1],
                    rot[1][0] * grad_first[0] + rot[1][1] * grad_first[1],
                ];
                rhs[vert_first][0] +=
                    area * (weight_mat[0][0] * rot_grad[0] + weight_mat[0][1] * rot_grad[1]);
                rhs[vert_first][1] +=
                    area * (weight_mat[0][1] * rot_grad[0] + weight_mat[1][1] * rot_grad[1]);

                for corner_second in 0..3 {
                    let vert_second = face[corner_second];
                    let grad_second = frame.grad[corner_second];
                    let coeff =
                        area * (grad_first[0] * grad_second[0] + grad_first[1] * grad_second[1]);
                    let block = [
                        [coeff * weight_mat[0][0], coeff * weight_mat[0][1]],
                        [coeff * weight_mat[0][1], coeff * weight_mat[1][1]],
                    ];
                    if vert_second == vert_first {
                        diag_blocks[vert_first][0][0] += block[0][0];
                        diag_blocks[vert_first][0][1] += block[0][1];
                        diag_blocks[vert_first][1][0] += block[1][0];
                        diag_blocks[vert_first][1][1] += block[1][1];
                    } else if vert_second == 0 {
                        // Pin vertex 0 cleanly into RHS while preserving SPD symmetry.
                        rhs[vert_first][0] -= block[0][0] * uvs[0][0] + block[0][1] * uvs[0][1];
                        rhs[vert_first][1] -= block[1][0] * uvs[0][0] + block[1][1] * uvs[0][1];
                    } else if off_slots[corner_first][corner_second] != NO_SLOT {
                        let off_slot = &mut off_blocks[off_slots[corner_first][corner_second]];
                        off_slot[0][0] += block[0][0];
                        off_slot[0][1] += block[0][1];
                        off_slot[1][0] += block[1][0];
                        off_slot[1][1] += block[1][1];
                    }
                }
            }
        }

        solve_block_jacobi_pcg_csr(
            &diag_blocks,
            &row_offsets,
            &col_indices,
            &off_blocks,
            &rhs,
            uvs,
            100,
            1e-6,
            &mut scratch,
        );

        let mut step_norm_sq = 0.0f64;
        for vert_i in 0..vert_count {
            let step_x = scratch.solution[vert_i][0] - uvs[vert_i][0];
            let step_y = scratch.solution[vert_i][1] - uvs[vert_i][1];
            delta[vert_i] = [step_x, step_y];
            step_norm_sq += step_x * step_x + step_y * step_y;
        }
        if step_norm_sq <= 1e-16 * total_3d_area {
            break;
        }

        // Exact quadratic flip-free step cap across all valid triangles.
        let max_alpha = max_flip_free_step(uvs, &delta, &disk.local_faces, frames, &valid_faces);
        let mut alpha = (0.85 * max_alpha).min(1.0);
        let mut improved = false;

        let max_backtrack = if guard_boundary { 18 } else { 14 };
        let min_alpha = if guard_boundary { 1e-6 } else { 1e-5 };
        for _bt in 0..max_backtrack {
            if alpha < min_alpha {
                break;
            }
            for vert_i in 0..vert_count {
                candidate[vert_i] = [
                    uvs[vert_i][0] + alpha * delta[vert_i][0],
                    uvs[vert_i][1] + alpha * delta[vert_i][1],
                ];
            }

            let any_flip = valid_faces
                .iter()
                .any(|&face_index| signed_uv_area(&candidate, disk.local_faces[face_index]) <= 1e-15);
            let boundary_hit = guard_boundary && boundary_self_intersects(&candidate, &disk.boundary_loop);
            if !any_flip && !boundary_hit {
                let cand_energy = total_sd_energy(&candidate, &disk.local_faces, frames, &valid_faces);
                if cand_energy < current_energy {
                    uvs.copy_from_slice(&candidate);
                    let rel_gain = (current_energy - cand_energy) / current_energy.max(1.0);
                    current_energy = cand_energy;
                    improved = true;
                    if rel_gain < 1e-5 {
                        return;
                    }
                    break;
                }
            }
            alpha *= 0.5;
        }

        if !improved {
            break;
        }
    }
}

#[inline]
fn slim_local_step(jac: [[f64; 2]; 2]) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    // 1. Polar decomposition J = R * S with det(R) = +1
    let r = closest_rotation_2x2(jac);
    // 2. Symmetric factor S = R^T * J
    let s00 = r[0][0] * jac[0][0] + r[1][0] * jac[1][0];
    let s01_raw = r[0][0] * jac[0][1] + r[1][0] * jac[1][1];
    let s10_raw = r[0][1] * jac[0][0] + r[1][1] * jac[1][0];
    let s11 = r[0][1] * jac[0][1] + r[1][1] * jac[1][1];
    let s01 = 0.5 * (s01_raw + s10_raw);

    // 3. Eigendecompose 2x2 symmetric S = V * diag(sigma1, sigma2) * V^T
    let phi = 0.5 * (2.0 * s01).atan2(s00 - s11);
    let cos_p = phi.cos();
    let sin_p = phi.sin();
    let v_mat = [[cos_p, -sin_p], [sin_p, cos_p]];

    // U = R * V
    let u_mat = [
        [
            r[0][0] * v_mat[0][0] + r[0][1] * v_mat[1][0],
            r[0][0] * v_mat[0][1] + r[0][1] * v_mat[1][1],
        ],
        [
            r[1][0] * v_mat[0][0] + r[1][1] * v_mat[1][0],
            r[1][0] * v_mat[0][1] + r[1][1] * v_mat[1][1],
        ],
    ];

    let trace = s00 + s11;
    let diff = s00 - s11;
    let rad = (diff * diff + 4.0 * s01 * s01).sqrt();
    let sigma1 = (0.5 * (trace + rad)).clamp(1e-4, 1e4);
    let sigma2 = (0.5 * (trace - rad)).clamp(1e-4, 1e4);

    // Singularity-free SLIM squared weights: w_i^2 = (s^3 + s^2 + s + 1) / (2 * s^3)
    let w1_sq = ((sigma1 * sigma1 * sigma1 + sigma1 * sigma1 + sigma1 + 1.0)
        / (2.0 * sigma1 * sigma1 * sigma1))
        .min(1e5);
    let w2_sq = ((sigma2 * sigma2 * sigma2 + sigma2 * sigma2 + sigma2 + 1.0)
        / (2.0 * sigma2 * sigma2 * sigma2))
        .min(1e5);

    // M = U * diag(w1_sq, w2_sq) * U^T
    let m00 = w1_sq * u_mat[0][0] * u_mat[0][0] + w2_sq * u_mat[0][1] * u_mat[0][1];
    let m01 = w1_sq * u_mat[0][0] * u_mat[1][0] + w2_sq * u_mat[0][1] * u_mat[1][1];
    let m11 = w1_sq * u_mat[1][0] * u_mat[1][0] + w2_sq * u_mat[1][1] * u_mat[1][1];

    (r, [[m00, m01], [m01, m11]])
}

fn solve_block_jacobi_pcg_csr(
    diag_blocks: &[[[f64; 2]; 2]],
    row_offsets: &[usize],
    col_indices: &[usize],
    off_blocks: &[[[f64; 2]; 2]],
    rhs: &[[f64; 2]],
    init: &[[f64; 2]],
    max_iters: usize,
    tol: f64,
    scratch: &mut SlimPcgScratch,
) {
    let vert_count = diag_blocks.len();
    scratch.solution.copy_from_slice(init);

    // Inverse 2x2 diagonal blocks as Jacobi preconditioner.
    for row in 0..vert_count {
        let block = diag_blocks[row];
        let det = block[0][0] * block[1][1] - block[0][1] * block[1][0];
        scratch.inv_diag[row] = if det.abs() <= 1e-18 {
            [[1.0, 0.0], [0.0, 1.0]]
        } else {
            let inv_det = 1.0 / det;
            [
                [block[1][1] * inv_det, -block[0][1] * inv_det],
                [-block[1][0] * inv_det, block[0][0] * inv_det],
            ]
        };
    }

    // Writes `matrix * vec_in` to `vec_out` and returns `vec_in . vec_out`. Every sum keeps the
    // row order of the separate loops it replaced, so results stay bit-identical.
    let mat_vec = |vec_in: &[[f64; 2]], vec_out: &mut [[f64; 2]]| -> f64 {
        let mut dot = 0.0f64;
        let rows = vec_out.iter_mut().zip(diag_blocks).zip(vec_in).zip(row_offsets.windows(2));
        for (((out, diag_block), own), row_range) in rows {
            let mut acc_x = diag_block[0][0] * own[0] + diag_block[0][1] * own[1];
            let mut acc_y = diag_block[1][0] * own[0] + diag_block[1][1] * own[1];
            let row_cols = &col_indices[row_range[0]..row_range[1]];
            let row_blocks = &off_blocks[row_range[0]..row_range[1]];
            for (&col, off) in row_cols.iter().zip(row_blocks) {
                let other = vec_in[col];
                acc_x += off[0][0] * other[0] + off[0][1] * other[1];
                acc_y += off[1][0] * other[0] + off[1][1] * other[1];
            }
            *out = [acc_x, acc_y];
            dot += own[0] * acc_x + own[1] * acc_y;
        }
        dot
    };

    mat_vec(&scratch.solution, &mut scratch.matrix_vec);

    let mut rhs_norm_sq = 0.0f64;
    let mut rz_old = 0.0f64;
    let mut res_norm_sq = 0.0f64;
    for row in 0..vert_count {
        let res_x = rhs[row][0] - scratch.matrix_vec[row][0];
        let res_y = rhs[row][1] - scratch.matrix_vec[row][1];
        scratch.residual[row] = [res_x, res_y];
        res_norm_sq += res_x * res_x + res_y * res_y;
        rhs_norm_sq += rhs[row][0] * rhs[row][0] + rhs[row][1] * rhs[row][1];
        let inv = scratch.inv_diag[row];
        let pre_x = inv[0][0] * res_x + inv[0][1] * res_y;
        let pre_y = inv[1][0] * res_x + inv[1][1] * res_y;
        scratch.precond_vec[row] = [pre_x, pre_y];
        scratch.direction_vec[row] = [pre_x, pre_y];
        rz_old += res_x * pre_x + res_y * pre_y;
    }

    let stop_sq = tol * tol * rhs_norm_sq.max(1e-16);

    for _iter in 0..max_iters {
        if res_norm_sq <= stop_sq || !rz_old.is_finite() || rz_old.abs() <= 1e-30 {
            break;
        }
        let dir_ap = mat_vec(&scratch.direction_vec, &mut scratch.matrix_dir_vec);
        if dir_ap <= 1e-30 || !dir_ap.is_finite() {
            break;
        }
        let alpha = rz_old / dir_ap;
        let mut rz_new = 0.0f64;
        res_norm_sq = 0.0;
        for row in 0..vert_count {
            scratch.solution[row][0] += alpha * scratch.direction_vec[row][0];
            scratch.solution[row][1] += alpha * scratch.direction_vec[row][1];
            let res_x = scratch.residual[row][0] - alpha * scratch.matrix_dir_vec[row][0];
            let res_y = scratch.residual[row][1] - alpha * scratch.matrix_dir_vec[row][1];
            scratch.residual[row] = [res_x, res_y];
            res_norm_sq += res_x * res_x + res_y * res_y;
            let inv = scratch.inv_diag[row];
            let pre_x = inv[0][0] * res_x + inv[0][1] * res_y;
            let pre_y = inv[1][0] * res_x + inv[1][1] * res_y;
            scratch.precond_vec[row] = [pre_x, pre_y];
            rz_new += res_x * pre_x + res_y * pre_y;
        }
        if !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for row in 0..vert_count {
            scratch.direction_vec[row][0] =
                scratch.precond_vec[row][0] + beta * scratch.direction_vec[row][0];
            scratch.direction_vec[row][1] =
                scratch.precond_vec[row][1] + beta * scratch.direction_vec[row][1];
        }
        rz_old = rz_new;
    }
}

fn max_flip_free_step(
    uvs: &[[f64; 2]],
    delta: &[[f64; 2]],
    faces: &[[usize; 3]],
    frames: &[TriFrame],
    valid_faces: &[usize],
) -> f64 {
    let mut min_root = 1.0f64;
    for &fi in valid_faces {
        let face = faces[fi];
        let jac = compute_jacobian(uvs, &face, &frames[fi]);
        let d_jac = compute_jacobian(delta, &face, &frames[fi]);
        let c_coeff = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        if c_coeff <= 0.0 {
            continue;
        }
        let b_coeff = jac[0][0] * d_jac[1][1] + d_jac[0][0] * jac[1][1]
            - jac[0][1] * d_jac[1][0]
            - d_jac[0][1] * jac[1][0];
        let a_coeff = d_jac[0][0] * d_jac[1][1] - d_jac[0][1] * d_jac[1][0];

        if a_coeff.abs() < 1e-15 {
            if b_coeff < -1e-15 {
                let root = -c_coeff / b_coeff;
                if root > 0.0 {
                    min_root = min_root.min(root);
                }
            }
        } else {
            let disc = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff;
            if disc >= 0.0 {
                let sqrt_d = disc.sqrt();
                let r1 = (-b_coeff - sqrt_d) / (2.0 * a_coeff);
                let r2 = (-b_coeff + sqrt_d) / (2.0 * a_coeff);
                if r1 > 0.0 {
                    min_root = min_root.min(r1);
                }
                if r2 > 0.0 {
                    min_root = min_root.min(r2);
                }
            }
        }
    }
    min_root.max(1e-6)
}

fn total_sd_energy(
    uvs: &[[f64; 2]],
    faces: &[[usize; 3]],
    frames: &[TriFrame],
    valid_faces: &[usize],
) -> f64 {
    let mut sum = 0.0f64;
    for &fi in valid_faces {
        let (_, sd) = triangle_svd_and_sd(uvs, &faces[fi], &frames[fi]);
        sum += frames[fi].area_3d * sd;
    }
    sum
}

fn tutte_initialize_pcg(disk: &ChartDisk) -> Vec<[f64; 2]> {
    let vert_count = disk.local_positions.len();
    let mut uvs = vec![[0.0, 0.0]; vert_count];
    let boundary = &disk.boundary_loop;
    let bnd_len = boundary.len();
    if bnd_len < 3 {
        return uvs;
    }

    let mut is_boundary = vec![false; vert_count];
    let mut arc_lengths = Vec::with_capacity(bnd_len);
    let mut total_perim = 0.0f64;
    for i in 0..bnd_len {
        let va = boundary[i];
        let vb = boundary[(i + 1) % bnd_len];
        is_boundary[va] = true;
        arc_lengths.push(total_perim);
        let seg_len = norm_sq3(sub3(disk.local_positions[vb], disk.local_positions[va]))
            .sqrt()
            .max(1e-6);
        total_perim += seg_len;
    }
    let radius = (total_perim / (2.0 * std::f64::consts::PI)).max(1e-3);
    for (i, &vert) in boundary.iter().enumerate() {
        let theta = 2.0 * std::f64::consts::PI * (arc_lengths[i] / total_perim.max(1e-8));
        uvs[vert] = [radius * theta.cos(), radius * theta.sin()];
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); vert_count];
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::default();
    for face in &disk.local_faces {
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            if seen_edges.insert(key) {
                let edge_len = norm_sq3(sub3(disk.local_positions[vb], disk.local_positions[va]))
                    .sqrt()
                    .max(1e-5);
                let weight = 1.0 / edge_len;
                adj[va].push((vb, weight));
                adj[vb].push((va, weight));
            }
        }
    }

    let mut interior_index = vec![usize::MAX; vert_count];
    let mut interior_verts = Vec::new();
    for vert in 0..vert_count {
        if !is_boundary[vert] && !adj[vert].is_empty() {
            interior_index[vert] = interior_verts.len();
            interior_verts.push(vert);
        }
    }

    let int_count = interior_verts.len();
    if int_count > 0 {
        let mut diag = vec![0.0f64; int_count];
        let mut int_neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); int_count];
        let mut rhs_x = vec![0.0f64; int_count];
        let mut rhs_y = vec![0.0f64; int_count];

        for (row, &vert) in interior_verts.iter().enumerate() {
            let mut sum_w = 0.0f64;
            for &(nbr, w) in &adj[vert] {
                sum_w += w;
                let nbr_row = interior_index[nbr];
                if nbr_row != usize::MAX {
                    int_neighbors[row].push((nbr_row, w));
                } else {
                    rhs_x[row] += w * uvs[nbr][0];
                    rhs_y[row] += w * uvs[nbr][1];
                }
            }
            diag[row] = sum_w.max(1e-12);
        }

        let pcg_iters = if int_count > 1500 { 800 } else { 400 };
        let sol_x = solve_scalar_jacobi_pcg(&diag, &int_neighbors, &rhs_x, pcg_iters, 1e-9);
        let sol_y = solve_scalar_jacobi_pcg(&diag, &int_neighbors, &rhs_y, pcg_iters, 1e-9);

        for (row, &vert) in interior_verts.iter().enumerate() {
            uvs[vert] = [sol_x[row], sol_y[row]];
        }

        let has_flip = |uv_pts: &[[f64; 2]]| -> bool {
            disk.local_faces.iter().any(|&f| {
                let p0 = disk.local_positions[f[0]];
                let p1 = disk.local_positions[f[1]];
                let p2 = disk.local_positions[f[2]];
                let twice_area_sq = norm_sq3(cross3(sub3(p1, p0), sub3(p2, p0)));
                twice_area_sq > 1e-24 && signed_uv_area(uv_pts, f) <= 1e-15
            })
        };

        // At least 10 pure convex Gauss-Seidel passes after PCG, continuing up to 45 if any
        // triangle remains degenerate/flipped on large organic meshes.
        for gs in 0..45 {
            for &vert in &interior_verts {
                let mut sum_w = 0.0f64;
                let mut acc_x = 0.0f64;
                let mut acc_y = 0.0f64;
                for &(nbr, w) in &adj[vert] {
                    acc_x += w * uvs[nbr][0];
                    acc_y += w * uvs[nbr][1];
                    sum_w += w;
                }
                if sum_w > 1e-12 {
                    uvs[vert] = [acc_x / sum_w, acc_y / sum_w];
                }
            }
            if gs >= 9 && !has_flip(&uvs) {
                break;
            }
        }

        // Uniform-weight Tutte fallback guarantees strict convex-combination flip-free embedding
        // even on anisotropic edge-length ratios in large organic charts.
        if has_flip(&uvs) {
            let mut u_diag = vec![0.0f64; int_count];
            let mut u_neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); int_count];
            let mut u_rhs_x = vec![0.0f64; int_count];
            let mut u_rhs_y = vec![0.0f64; int_count];
            for (row, &vert) in interior_verts.iter().enumerate() {
                u_diag[row] = adj[vert].len().max(1) as f64;
                for &(nbr, _) in &adj[vert] {
                    let nbr_row = interior_index[nbr];
                    if nbr_row != usize::MAX {
                        u_neighbors[row].push((nbr_row, 1.0));
                    } else {
                        u_rhs_x[row] += uvs[nbr][0];
                        u_rhs_y[row] += uvs[nbr][1];
                    }
                }
            }
            let usol_x = solve_scalar_jacobi_pcg(&u_diag, &u_neighbors, &u_rhs_x, 600, 1e-10);
            let usol_y = solve_scalar_jacobi_pcg(&u_diag, &u_neighbors, &u_rhs_y, 600, 1e-10);
            for (row, &vert) in interior_verts.iter().enumerate() {
                uvs[vert] = [usol_x[row], usol_y[row]];
            }
            for gs in 0..60 {
                for &vert in &interior_verts {
                    let deg = adj[vert].len();
                    if deg > 0 {
                        let mut acc_x = 0.0f64;
                        let mut acc_y = 0.0f64;
                        for &(nbr, _) in &adj[vert] {
                            acc_x += uvs[nbr][0];
                            acc_y += uvs[nbr][1];
                        }
                        uvs[vert] = [acc_x / deg as f64, acc_y / deg as f64];
                    }
                }
                if gs >= 5 && !has_flip(&uvs) {
                    break;
                }
            }
        }
    }

    uvs
}

fn solve_scalar_jacobi_pcg(
    diag: &[f64],
    neighbors: &[Vec<(usize, f64)>],
    rhs: &[f64],
    max_iters: usize,
    tol: f64,
) -> Vec<f64> {
    let size = diag.len();
    let mut solution = vec![0.0f64; size];
    let mut residual = rhs.to_vec();
    let mut z_vec: Vec<f64> = residual
        .iter()
        .zip(diag.iter())
        .map(|(&r, &d)| r / d)
        .collect();
    let mut p_vec = z_vec.clone();
    let mut rz_old: f64 = residual.iter().zip(z_vec.iter()).map(|(&r, &z)| r * z).sum();
    let rhs_norm_sq: f64 = rhs.iter().map(|&b| b * b).sum();
    let stop_sq = tol * tol * rhs_norm_sq.max(1e-16);
    let mut ap = vec![0.0f64; size];

    for _iter in 0..max_iters {
        let res_sq: f64 = residual.iter().map(|&r| r * r).sum();
        if res_sq <= stop_sq || !rz_old.is_finite() || rz_old <= 1e-30 {
            break;
        }
        for i in 0..size {
            let mut row_acc = diag[i] * p_vec[i];
            for &(nbr, w) in &neighbors[i] {
                row_acc -= w * p_vec[nbr];
            }
            ap[i] = row_acc;
        }
        let p_ap: f64 = p_vec.iter().zip(ap.iter()).map(|(&p_val, &ap_val)| p_val * ap_val).sum();
        if p_ap <= 1e-30 || !p_ap.is_finite() {
            break;
        }
        let alpha = rz_old / p_ap;
        for i in 0..size {
            solution[i] += alpha * p_vec[i];
            residual[i] -= alpha * ap[i];
            z_vec[i] = residual[i] / diag[i];
        }
        let rz_new: f64 = residual.iter().zip(z_vec.iter()).map(|(&r, &z)| r * z).sum();
        if !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 0..size {
            p_vec[i] = z_vec[i] + beta * p_vec[i];
        }
        rz_old = rz_new;
    }
    solution
}

fn boundary_self_intersects(uvs: &[[f64; 2]], boundary_loop: &[usize]) -> bool {
    let count = boundary_loop.len();
    if count < 4 {
        return false;
    }
    let mut segments = Vec::with_capacity(count);
    for segment_index in 0..count {
        let vert_a = boundary_loop[segment_index];
        let vert_b = boundary_loop[(segment_index + 1) % count];
        let point_a = uvs[vert_a];
        let point_b = uvs[vert_b];
        let min_xy = [point_a[0].min(point_b[0]), point_a[1].min(point_b[1])];
        let max_xy = [point_a[0].max(point_b[0]), point_a[1].max(point_b[1])];
        segments.push((point_a, point_b, min_xy, max_xy, vert_a, vert_b));
    }

    segments.sort_unstable_by(|left, right| left.2[0].total_cmp(&right.2[0]));

    for first in 0..count {
        let (seg_a1, seg_a2, min_a, max_a, vert_a1, vert_a2) = segments[first];
        for second in (first + 1)..count {
            let (seg_b1, seg_b2, min_b, max_b, vert_b1, vert_b2) = segments[second];
            if min_b[0] > max_a[0] {
                break;
            }
            if vert_a1 == vert_b1
                || vert_a1 == vert_b2
                || vert_a2 == vert_b1
                || vert_a2 == vert_b2
            {
                continue;
            }
            if max_a[1] < min_b[1] || max_b[1] < min_a[1] {
                continue;
            }
            if segments_intersect_2d(seg_a1, seg_a2, seg_b1, seg_b2) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn orient2d(pt_a: [f64; 2], pt_b: [f64; 2], pt_c: [f64; 2]) -> f64 {
    (pt_b[0] - pt_a[0]) * (pt_c[1] - pt_a[1]) - (pt_b[1] - pt_a[1]) * (pt_c[0] - pt_a[0])
}

#[inline]
fn segments_intersect_2d(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> bool {
    let len_a = ((a2[0] - a1[0]).powi(2) + (a2[1] - a1[1]).powi(2)).sqrt();
    let len_b = ((b2[0] - b1[0]).powi(2) + (b2[1] - b1[1]).powi(2)).sqrt();
    if len_a <= 1e-12 || len_b <= 1e-12 {
        return false;
    }
    let d1 = orient2d(b1, b2, a1);
    let d2 = orient2d(b1, b2, a2);
    let d3 = orient2d(a1, a2, b1);
    let d4 = orient2d(a1, a2, b2);
    let eps = 1e-9 * len_a * len_b;

    ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps))
        && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))
}

fn finalize_chart_metrics(
    disk: &ChartDisk,
    mut uvs: Vec<[f64; 2]>,
    frames: &[TriFrame],
    total_3d_area: f64,
) -> ParameterizedChart {
    let face_count = disk.local_faces.len();
    let final_2d_area: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face).abs())
        .sum();
    if final_2d_area > 1e-14 && total_3d_area > 1e-14 {
        let scale = (total_3d_area / final_2d_area).sqrt();
        for uv in &mut uvs {
            uv[0] *= scale;
            uv[1] *= scale;
        }
    }

    let mut sd_values = Vec::with_capacity(face_count);
    let mut weighted_sd = 0.0f64;
    let mut valid_weight = 0.0f64;
    for (fi, face) in disk.local_faces.iter().enumerate() {
        if frames[fi].area_3d <= 1e-12 {
            continue;
        }
        let (_, sd) = triangle_svd_and_sd(&uvs, face, &frames[fi]);
        let capped = sd.min(1e4);
        sd_values.push(capped);
        weighted_sd += capped * frames[fi].area_3d;
        valid_weight += frames[fi].area_3d;
    }

    let sym_dirichlet_mean = if valid_weight > 1e-12 {
        weighted_sd / valid_weight
    } else {
        2.0
    };
    sd_values.sort_by(|a_val, b_val| a_val.partial_cmp(b_val).unwrap());
    let sym_dirichlet_p95 = if sd_values.is_empty() {
        2.0
    } else {
        let p95_index = ((sd_values.len() - 1) as f64 * 0.95).round() as usize;
        sd_values[p95_index.min(sd_values.len() - 1)]
    };

    let has_flipped = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .any(|(face, frame)| frame.area_3d > 1e-12 && signed_uv_area(&uvs, *face) <= 1e-10);
    let has_defects = has_flipped || boundary_self_intersects(&uvs, &disk.boundary_loop);

    ParameterizedChart {
        disk: disk.clone(),
        uvs,
        sym_dirichlet_mean,
        sym_dirichlet_p95,
        area_3d: total_3d_area,
        has_defects,
        axis_aligned: false,
        lock_orientation: false,
    }
}

fn split_oversized_thin_ribbons(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) {
    let total_3d_area: f64 = charts.iter().map(|c| c.area_3d.max(0.0)).sum();
    if total_3d_area <= 1e-12 || charts.is_empty() {
        return;
    }
    let max_ribbon_len = 0.78 * (total_3d_area / config.udim_tiles.max(1) as f64).sqrt();
    if max_ribbon_len <= 1e-9 {
        return;
    }

    let mut out_charts: Vec<ParameterizedChart> = Vec::with_capacity(charts.len());
    for chart in charts.drain(..) {
        let tri_count = chart.disk.local_faces.len();
        let vert_count = chart.disk.local_positions.len();
        if tri_count < 32 || vert_count < 6 || chart.area_3d <= 1e-12 {
            out_charts.push(chart);
            continue;
        }

        let mut used_vert = vec![false; vert_count];
        let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
        for (fi, &tri) in chart.disk.local_faces.iter().enumerate() {
            for c in 0..3 {
                let va = tri[c];
                let vb = tri[(c + 1) % 3];
                used_vert[va] = true;
                let key = if va < vb { (va, vb) } else { (vb, va) };
                edge_tris.entry(key).or_default().push(fi);
            }
        }
        let mut is_bnd = vec![false; vert_count];
        for &bv in &chart.disk.boundary_loop {
            if bv < vert_count {
                is_bnd[bv] = true;
            }
        }
        let zero_interior_verts = (0..vert_count).all(|v| !used_vert[v] || is_bnd[v]);
        if !zero_interior_verts {
            out_charts.push(chart);
            continue;
        }

        let mut tri_adj: Vec<Vec<usize>> = vec![Vec::new(); tri_count];
        for tris in edge_tris.values() {
            if tris.len() == 2 && tris[0] != tris[1] {
                let a = tris[0];
                let b = tris[1];
                if !tri_adj[a].contains(&b) {
                    tri_adj[a].push(b);
                }
                if !tri_adj[b].contains(&a) {
                    tri_adj[b].push(a);
                }
            }
        }

        let bfs_farthest = |src: usize| -> (usize, Vec<usize>) {
            let mut dist = vec![usize::MAX; tri_count];
            let mut parent = vec![usize::MAX; tri_count];
            let mut q = VecDeque::new();
            dist[src] = 0;
            q.push_back(src);
            let mut far = src;
            while let Some(u) = q.pop_front() {
                if dist[u] > dist[far] || (dist[u] == dist[far] && u < far) {
                    far = u;
                }
                for &w in &tri_adj[u] {
                    if dist[w] == usize::MAX {
                        dist[w] = dist[u] + 1;
                        parent[w] = u;
                        q.push_back(w);
                    }
                }
            }
            (far, parent)
        };
        let (u, _) = bfs_farthest(0);
        let (v, parent) = bfs_farthest(u);
        let mut chain = Vec::new();
        let mut cur = v;
        while cur != usize::MAX {
            chain.push(cur);
            cur = parent[cur];
        }
        chain.reverse();

        let off_spine = tri_count.saturating_sub(chain.len());
        if chain.len() < 24 || off_spine > 32 || off_spine * 3 > chain.len() {
            out_charts.push(chart);
            continue;
        }

        let tri_centroid = |fi: usize| -> [f64; 3] {
            let t = chart.disk.local_faces[fi];
            let p0 = chart.disk.local_positions[t[0]];
            let p1 = chart.disk.local_positions[t[1]];
            let p2 = chart.disk.local_positions[t[2]];
            [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ]
        };
        let mut spine_len = 0.0f64;
        for pair in chain.windows(2) {
            let d = sub3(tri_centroid(pair[1]), tri_centroid(pair[0]));
            spine_len += norm_sq3(d).sqrt();
        }

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for (vi, &uv) in chart.uvs.iter().enumerate() {
            if used_vert[vi] {
                u_min = u_min.min(uv[0]);
                u_max = u_max.max(uv[0]);
                v_min = v_min.min(uv[1]);
                v_max = v_max.max(uv[1]);
            }
        }
        let uv_fill = chart.area_3d / ((u_max - u_min).max(0.0) * (v_max - v_min).max(0.0)).max(1e-12);
        let should_split = spine_len > max_ribbon_len
            || (off_spine >= 4 && uv_fill < 0.15 && spine_len > 0.45 * max_ribbon_len);
        if !should_split {
            out_charts.push(chart);
            continue;
        }

        let mut best_parity = 0usize;
        let mut best_key: Option<(usize, f64)> = None;
        for parity in 0..2usize {
            let mut valid_pairs = 0usize;
            let mut failed_pairs = 0usize;
            let mut score_sum = 0.0f64;
            let mut idx = parity;
            while idx + 1 < chain.len() {
                if let Some((_, s)) = eval_tri_pair_quad(&chart, chain[idx], chain[idx + 1]) {
                    valid_pairs += 1;
                    score_sum += s;
                } else {
                    failed_pairs += 1;
                }
                idx += 2;
            }
            if valid_pairs == 0 {
                continue;
            }
            let mean_score = score_sum / valid_pairs as f64;
            let cand_key = (failed_pairs, mean_score);
            if best_key.as_ref().is_none_or(|b| {
                cand_key.0 < b.0 || (cand_key.0 == b.0 && cand_key.1 < b.1)
            }) {
                best_key = Some(cand_key);
                best_parity = parity;
            }
        }

        let mut on_chain = vec![false; tri_count];
        let mut chain_pos = vec![usize::MAX; tri_count];
        let mut chain_gids: HashSet<u32> = HashSet::default();
        for (pos_i, &fi) in chain.iter().enumerate() {
            on_chain[fi] = true;
            chain_pos[fi] = pos_i;
            chain_gids.insert(mesh.face_groups[chart.disk.global_faces[fi]]);
        }

        let mut seen_branch = vec![false; tri_count];
        let mut detached_branches: Vec<Vec<usize>> = Vec::new();
        let mut attached_branches: Vec<(usize, Vec<usize>)> = Vec::new();
        for seed in 0..tri_count {
            if on_chain[seed] || seen_branch[seed] {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            let mut attach_pos: Option<usize> = None;
            seen_branch[seed] = true;
            q.push_back(seed);
            while let Some(u_f) = q.pop_front() {
                comp.push(u_f);
                for &nbr in &tri_adj[u_f] {
                    if on_chain[nbr] {
                        if attach_pos.is_none() {
                            attach_pos = Some(chain_pos[nbr]);
                        }
                    } else if !seen_branch[nbr] {
                        seen_branch[nbr] = true;
                        q.push_back(nbr);
                    }
                }
            }
            let distinct_from_chain = comp
                .iter()
                .all(|&fi| !chain_gids.contains(&mesh.face_groups[chart.disk.global_faces[fi]]));
            if comp.len() >= 4 && distinct_from_chain {
                detached_branches.push(comp);
            } else {
                attached_branches.push((attach_pos.unwrap_or(0), comp));
            }
        }

        let pieces = ((spine_len / max_ribbon_len).ceil() as usize).clamp(1, 4);
        if pieces <= 1 && detached_branches.is_empty() {
            out_charts.push(chart);
            continue;
        }

        let mut cut_indices: Vec<usize> = vec![0];
        let mut prev_cut = 0usize;
        for k in 1..pieces {
            let raw = (k * chain.len()) / pieces;
            let mut cut_idx = best_parity + ((raw.saturating_sub(best_parity) + 1) / 2) * 2;
            let min_cut = prev_cut + 2;
            let max_cut = chain.len().saturating_sub(2);
            if min_cut <= max_cut {
                cut_idx = cut_idx.clamp(min_cut, max_cut);
                let g_prev = mesh.face_groups[chart.disk.global_faces[chain[cut_idx - 1]]];
                let g_cur = mesh.face_groups[chart.disk.global_faces[chain[cut_idx]]];
                if g_prev == g_cur {
                    if cut_idx + 1 <= max_cut
                        && mesh.face_groups[chart.disk.global_faces[chain[cut_idx + 1]]] != g_cur
                    {
                        cut_idx += 1;
                    } else if cut_idx > min_cut
                        && mesh.face_groups[chart.disk.global_faces[chain[cut_idx - 2]]] != g_prev
                    {
                        cut_idx -= 1;
                    }
                }
                if cut_idx > prev_cut && cut_idx < chain.len() {
                    cut_indices.push(cut_idx);
                    prev_cut = cut_idx;
                }
            }
        }
        cut_indices.push(chain.len());

        let spine_piece_count = cut_indices.len() - 1;
        let mut sub_groups: Vec<Vec<usize>> = (0..spine_piece_count)
            .map(|pi| {
                chain[cut_indices[pi]..cut_indices[pi + 1]]
                    .iter()
                    .map(|&fi| chart.disk.global_faces[fi])
                    .collect()
            })
            .collect();

        for (attach_pos, comp) in attached_branches {
            let target_piece = cut_indices
                .windows(2)
                .position(|w| attach_pos >= w[0] && attach_pos < w[1])
                .unwrap_or(spine_piece_count - 1);
            for fi in comp {
                sub_groups[target_piece].push(chart.disk.global_faces[fi]);
            }
        }
        for comp in detached_branches {
            sub_groups.push(
                comp.into_iter()
                    .map(|fi| chart.disk.global_faces[fi])
                    .collect(),
            );
        }

        if sub_groups.len() < 2 || sub_groups.iter().any(|g| g.is_empty()) {
            out_charts.push(chart);
            continue;
        }

        let mut replacement: Vec<ParameterizedChart> = Vec::with_capacity(sub_groups.len());
        let mut all_ok = true;
        for sub_faces in sub_groups {
            let disks = cut_group_to_disks(mesh, &sub_faces, cut_costs, 0);
            if disks.is_empty() {
                all_ok = false;
                break;
            }
            for disk in disks {
                let mut pc = parameterize_single_disk_with_iters(&disk, config.slim_iters);
                if pc.has_defects {
                    let guarded =
                        parameterize_single_disk_guarded_with_iters(&disk, config.slim_iters);
                    if !guarded.has_defects {
                        pc = guarded;
                    }
                }
                if pc.has_defects
                    || !pc.sym_dirichlet_mean.is_finite()
                    || pc.sym_dirichlet_mean > 3.5
                {
                    all_ok = false;
                    break;
                }
                replacement.push(pc);
            }
            if !all_ok {
                break;
            }
        }

        if all_ok && replacement.len() >= 2 {
            out_charts.extend(replacement);
        } else {
            out_charts.push(chart);
        }
    }
    *charts = out_charts;
}

fn rectify_quad_grids(
    mesh: &PreparedMesh,
    charts: &mut [ParameterizedChart],
    straighten_tolerance: f64,
    recover_tri_quads: bool,
) -> usize {
    let mut rectified_count = 0usize;
    for chart in charts.iter_mut() {
        if let Some(rectified) =
            rectify_quad_grid_chart(mesh, chart, straighten_tolerance, recover_tri_quads)
        {
            *chart = rectified;
            rectified_count += 1;
        }
    }
    rectified_count
}

fn reconstruct_quad_from_tri_pair(f0: [usize; 3], f1: [usize; 3]) -> Option<[usize; 4]> {
    for k in 0..3 {
        let a = f0[k];
        let b = f0[(k + 1) % 3];
        let c = f0[(k + 2) % 3];
        for m in 0..3 {
            if f1[m] == b && f1[(m + 1) % 3] == a {
                let d = f1[(m + 2) % 3];
                if a != b && a != c && a != d && b != c && b != d && c != d {
                    return Some([a, d, b, c]);
                }
            }
        }
    }
    None
}

fn rotate_quad_to_start(quad: [usize; 4], start_vert: usize) -> Option<[usize; 4]> {
    for rot in 0..4 {
        if quad[rot] == start_vert {
            return Some([
                quad[rot],
                quad[(rot + 1) % 4],
                quad[(rot + 2) % 4],
                quad[(rot + 3) % 4],
            ]);
        }
    }
    None
}

fn eval_tri_pair_quad(
    chart: &ParameterizedChart,
    f0: usize,
    f1: usize,
) -> Option<([usize; 4], f64)> {
    let t0 = chart.disk.local_faces[f0];
    let t1 = chart.disk.local_faces[f1];
    let q = reconstruct_quad_from_tri_pair(t0, t1)?;
    let pos = &chart.disk.local_positions;
    let uvs = &chart.uvs;

    let (n0, n0_len) = crate::mesh::normalize3(cross3(
        sub3(pos[t0[1]], pos[t0[0]]),
        sub3(pos[t0[2]], pos[t0[0]]),
    ));
    let (n1, n1_len) = crate::mesh::normalize3(cross3(
        sub3(pos[t1[1]], pos[t1[0]]),
        sub3(pos[t1[2]], pos[t1[0]]),
    ));
    if n0_len <= 1e-12 || n1_len <= 1e-12 {
        return None;
    }
    let dot_n = dot3(n0, n1);
    if dot_n < 0.70 {
        return None;
    }

    let mut edge_len = [0.0f64; 4];
    for k in 0..4 {
        let l = norm_sq3(sub3(pos[q[(k + 1) % 4]], pos[q[k]])).sqrt();
        if l <= 1e-10 {
            return None;
        }
        edge_len[k] = l;
    }

    let mut pos_cross = 0usize;
    let mut neg_cross = 0usize;
    for k in 0..4 {
        let u0 = uvs[q[k]];
        let u1 = uvs[q[(k + 1) % 4]];
        let u2 = uvs[q[(k + 2) % 4]];
        let c = (u1[0] - u0[0]) * (u2[1] - u1[1]) - (u1[1] - u0[1]) * (u2[0] - u1[0]);
        if c > 1e-12 {
            pos_cross += 1;
        } else if c < -1e-12 {
            neg_cross += 1;
        } else {
            return None;
        }
    }
    if pos_cross != 4 && neg_cross != 4 {
        return None;
    }

    let mut ortho_err = 0.0f64;
    for k in 0..4 {
        let vp = pos[q[(k + 3) % 4]];
        let vc = pos[q[k]];
        let vn = pos[q[(k + 1) % 4]];
        let (dp, lp) = crate::mesh::normalize3(sub3(vp, vc));
        let (dn, ln) = crate::mesh::normalize3(sub3(vn, vc));
        if lp <= 1e-12 || ln <= 1e-12 {
            return None;
        }
        ortho_err += dot3(dp, dn).abs();
    }
    if ortho_err > 1.40 {
        return None;
    }

    let opp_err = (edge_len[0] - edge_len[2]).abs() / edge_len[0].max(edge_len[2])
        + (edge_len[1] - edge_len[3]).abs() / edge_len[1].max(edge_len[3]);
    let diag = norm_sq3(sub3(pos[q[2]], pos[q[0]])).sqrt();
    let short_side = edge_len[0].max(edge_len[2]).min(edge_len[1].max(edge_len[3]));
    let rung_penalty = if diag < 0.85 * short_side { 1.5 } else { 0.0 };
    let score = ortho_err + 0.25 * opp_err + 0.30 * (1.0 - dot_n) + rung_penalty;
    Some((q, score))
}

fn recover_virtual_quads_from_tris(
    chart: &ParameterizedChart,
) -> Option<(Vec<[usize; 4]>, Vec<usize>, Vec<[usize; 3]>)> {
    let vert_count = chart.disk.local_positions.len();
    let tri_count = chart.disk.local_faces.len();
    if tri_count < 4 || vert_count < 6 {
        return None;
    }

    let mut edge_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    let mut used_vert = vec![false; vert_count];
    for (fi, &tri) in chart.disk.local_faces.iter().enumerate() {
        for c in 0..3 {
            let va = tri[c];
            let vb = tri[(c + 1) % 3];
            used_vert[va] = true;
            let key = if va < vb { (va, vb) } else { (vb, va) };
            edge_tris.entry(key).or_default().push(fi);
        }
    }

    let mut tri_adj: Vec<Vec<usize>> = vec![Vec::new(); tri_count];
    for tris in edge_tris.values() {
        if tris.len() == 2 && tris[0] != tris[1] {
            let a = tris[0];
            let b = tris[1];
            if !tri_adj[a].contains(&b) {
                tri_adj[a].push(b);
            }
            if !tri_adj[b].contains(&a) {
                tri_adj[b].push(a);
            }
        }
    }

    // Path A: 1-quad-wide triangulated strip / ribbon via dual-tree diameter (zero interior vertices).
    let mut is_bnd = vec![false; vert_count];
    for &bv in &chart.disk.boundary_loop {
        if bv < vert_count {
            is_bnd[bv] = true;
        }
    }
    let zero_interior_verts = (0..vert_count).all(|v| !used_vert[v] || is_bnd[v]);
    if zero_interior_verts && tri_count >= 4 {
        let bfs_farthest = |src: usize| -> (usize, Vec<usize>) {
            let mut dist = vec![usize::MAX; tri_count];
            let mut parent = vec![usize::MAX; tri_count];
            let mut q = VecDeque::new();
            dist[src] = 0;
            q.push_back(src);
            let mut far = src;
            while let Some(u) = q.pop_front() {
                if dist[u] > dist[far] || (dist[u] == dist[far] && u < far) {
                    far = u;
                }
                for &w in &tri_adj[u] {
                    if dist[w] == usize::MAX {
                        dist[w] = dist[u] + 1;
                        parent[w] = u;
                        q.push_back(w);
                    }
                }
            }
            (far, parent)
        };
        let (u, _) = bfs_farthest(0);
        let (v, parent) = bfs_farthest(u);
        let mut chain = Vec::new();
        let mut cur = v;
        while cur != usize::MAX {
            chain.push(cur);
            cur = parent[cur];
        }
        chain.reverse();

        let off_spine = tri_count.saturating_sub(chain.len());
        if chain.len() >= 4 && off_spine <= 22 {
            let mut on_chain = vec![false; tri_count];
            for &fi in &chain {
                on_chain[fi] = true;
            }
            let mut best_choice: Option<(f64, Vec<[usize; 4]>, Vec<usize>, Vec<[usize; 3]>)> = None;
            for parity in 0..2usize {
                let mut quads = Vec::new();
                let mut q_tris = Vec::new();
                let mut caps = Vec::new();
                let mut score_sum = 0.0f64;
                let mut valid = true;

                let mut idx = 0usize;
                if parity == 1 {
                    caps.push(chart.disk.local_faces[chain[0]]);
                    idx = 1;
                }
                while idx + 1 < chain.len() {
                    let fa = chain[idx];
                    let fb = chain[idx + 1];
                    if let Some((q, s)) = eval_tri_pair_quad(chart, fa, fb) {
                        quads.push(q);
                        q_tris.push(fa);
                        q_tris.push(fb);
                        score_sum += s;
                    } else {
                        valid = false;
                        break;
                    }
                    idx += 2;
                }
                if valid && idx < chain.len() {
                    caps.push(chart.disk.local_faces[chain[idx]]);
                }
                if valid {
                    for (fi, &tri) in chart.disk.local_faces.iter().enumerate() {
                        if !on_chain[fi] {
                            caps.push(tri);
                        }
                    }
                }
                if valid
                    && quads.len() >= 2
                    && caps.len() <= 24
                    && caps.len() * 3 <= quads.len()
                {
                    let metric = (score_sum / quads.len() as f64) + 0.15 * (caps.len() as f64);
                    if best_choice.as_ref().is_none_or(|b| metric < b.0) {
                        best_choice = Some((metric, quads, q_tris, caps));
                    }
                }
            }
            if let Some((_, quads, q_tris, caps)) = best_choice {
                return Some((quads, q_tris, caps));
            }
        }
    }

    // Path B: general M x N triangulated grid via lowest-score greedy disjoint triangle pairing.
    let mut pair_cands: Vec<(f64, usize, usize, [usize; 4])> = Vec::new();
    for tris in edge_tris.values() {
        if tris.len() != 2 || tris[0] == tris[1] {
            continue;
        }
        let (a, b) = if tris[0] < tris[1] {
            (tris[0], tris[1])
        } else {
            (tris[1], tris[0])
        };
        if let Some((q, score)) = eval_tri_pair_quad(chart, a, b) {
            pair_cands.push((score, a, b, q));
        }
    }
    if pair_cands.len() < 2 {
        return None;
    }
    pair_cands.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });

    let mut paired = vec![false; tri_count];
    let mut quads = Vec::new();
    let mut q_tris = Vec::new();
    for &(_, a, b, q) in &pair_cands {
        if !paired[a] && !paired[b] {
            paired[a] = true;
            paired[b] = true;
            quads.push(q);
            q_tris.push(a);
            q_tris.push(b);
        }
    }
    let mut caps = Vec::new();
    for (fi, &tri) in chart.disk.local_faces.iter().enumerate() {
        if !paired[fi] {
            caps.push(tri);
        }
    }
    if quads.len() >= 2 && caps.len() <= 6 && caps.len() * 3 <= quads.len() {
        Some((quads, q_tris, caps))
    } else {
        None
    }
}

/// Rectifies a chart whose polygon-level topology is an `M x N` rectangular quad grid
/// (pure quads or quad-dominant strips capped by up to 6 boundary-attached triangles, including
/// virtual quad recovery for triangulated hard-surface strips) into an axis-aligned UV layout
/// preserving average 3D edge lengths, gated by flip/defect checks and `straighten_tolerance`.
fn rectify_quad_grid_chart(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    straighten_tolerance: f64,
    recover_tri_quads: bool,
) -> Option<ParameterizedChart> {
    let vert_count = chart.disk.local_positions.len();
    let tri_count = chart.disk.local_faces.len();
    if tri_count < 4 || vert_count < 6 {
        return None;
    }

    let mut groups: HashMap<u32, Vec<usize>> = HashMap::default();
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        let gid = mesh.face_groups[global_f];
        groups.entry(gid).or_default().push(local_f);
    }

    let mut quads: Vec<[usize; 4]> = Vec::with_capacity(groups.len());
    let mut quad_tri_indices: Vec<usize> = Vec::with_capacity(tri_count);
    let mut tri_caps: Vec<[usize; 3]> = Vec::new();
    let mut fallback_needed = groups.len() < 2;

    if !fallback_needed {
        let mut gid_keys: Vec<u32> = groups.keys().copied().collect();
        gid_keys.sort_unstable();

        for gid in gid_keys {
            let tris = &groups[&gid];
            match tris.len() {
                2 => {
                    let f0 = chart.disk.local_faces[tris[0]];
                    let f1 = chart.disk.local_faces[tris[1]];
                    if let Some(q) = reconstruct_quad_from_tri_pair(f0, f1) {
                        quads.push(q);
                        quad_tri_indices.push(tris[0]);
                        quad_tri_indices.push(tris[1]);
                    } else {
                        fallback_needed = true;
                        break;
                    }
                }
                1 => {
                    tri_caps.push(chart.disk.local_faces[tris[0]]);
                }
                _ => {
                    fallback_needed = true;
                    break;
                }
            }
        }
    }

    if fallback_needed || quads.len() < 2 {
        if recover_tri_quads && tri_count >= 4 {
            let (rq, rqt, rcaps) = recover_virtual_quads_from_tris(chart)?;
            quads = rq;
            quad_tri_indices = rqt;
            tri_caps = rcaps;
        } else {
            return None;
        }
    }

    let quad_count = quads.len();
    let max_tri_caps = if recover_tri_quads { 24 } else { 6 };
    if quad_count < 2 || tri_caps.len() > max_tri_caps || tri_caps.len() * 3 > quad_count {
        return None;
    }

    let mut used_in_quad = vec![false; vert_count];
    let mut vert_quads: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    let mut quad_edge_map: HashMap<(usize, usize), Vec<(usize, usize, usize)>> = HashMap::default();
    for (qi, &quad) in quads.iter().enumerate() {
        for slot in 0..4 {
            let u = quad[slot];
            let w = quad[(slot + 1) % 4];
            used_in_quad[u] = true;
            vert_quads[u].push(qi);
            let key = if u < w { (u, w) } else { (w, u) };
            quad_edge_map.entry(key).or_default().push((qi, u, w));
        }
    }
    let quad_vert_count = used_in_quad.iter().filter(|&&b| b).count();

    let mut is_bnd_vert = vec![false; vert_count];
    for entries in quad_edge_map.values() {
        match entries.len() {
            1 => {
                let (_, u, w) = entries[0];
                is_bnd_vert[u] = true;
                is_bnd_vert[w] = true;
            }
            2 => {
                let (q0, u0, w0) = entries[0];
                let (q1, u1, w1) = entries[1];
                if q0 == q1 || u0 != w1 || w0 != u1 {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let mut corners: Vec<usize> = Vec::with_capacity(4);
    for v in 0..vert_count {
        if !used_in_quad[v] {
            continue;
        }
        let valence = vert_quads[v].len();
        if !is_bnd_vert[v] {
            if valence != 4 {
                return None;
            }
        } else if valence == 1 {
            corners.push(v);
        } else if valence != 2 {
            return None;
        }
    }
    if corners.len() != 4 {
        return None;
    }

    let c0 = *corners.iter().min()?;
    let q0 = vert_quads[c0][0];
    let q0_rot = rotate_quad_to_start(quads[q0], c0)?;

    let mut visited_quad = vec![false; quad_count];
    visited_quad[q0] = true;

    let mut cur_row_quads: Vec<(usize, [usize; 4])> = vec![(q0, q0_rot)];
    let mut row0_verts = vec![q0_rot[0], q0_rot[1]];
    let mut row1_verts = vec![q0_rot[3], q0_rot[2]];

    loop {
        let (cur_q, cur_rot) = *cur_row_quads.last()?;
        let right_u = cur_rot[1];
        let right_w = cur_rot[2];
        let edge_key = if right_u < right_w {
            (right_u, right_w)
        } else {
            (right_w, right_u)
        };
        let entries = quad_edge_map.get(&edge_key)?;
        if entries.len() == 1 {
            break;
        }
        let next_q = if entries[0].0 == cur_q {
            entries[1].0
        } else {
            entries[0].0
        };
        if visited_quad[next_q] {
            return None;
        }
        let next_rot = rotate_quad_to_start(quads[next_q], right_u)?;
        if next_rot[3] != right_w {
            return None;
        }
        visited_quad[next_q] = true;
        row0_verts.push(next_rot[1]);
        row1_verts.push(next_rot[2]);
        cur_row_quads.push((next_q, next_rot));
        if cur_row_quads.len() > quad_count {
            return None;
        }
    }

    let cols = cur_row_quads.len();
    let mut grid: Vec<Vec<usize>> = vec![row0_verts, row1_verts];

    loop {
        let (first_q, first_rot) = cur_row_quads[0];
        let top_right = first_rot[2];
        let top_left = first_rot[3];
        let first_edge = if top_right < top_left {
            (top_right, top_left)
        } else {
            (top_left, top_right)
        };
        if quad_edge_map.get(&first_edge)?.len() == 1 {
            for &(_, rot) in cur_row_quads.iter().skip(1) {
                let u = rot[2];
                let w = rot[3];
                let key = if u < w { (u, w) } else { (w, u) };
                if quad_edge_map.get(&key)?.len() != 1 {
                    return None;
                }
            }
            let _ = first_q;
            break;
        }

        let mut next_row_quads: Vec<(usize, [usize; 4])> = Vec::with_capacity(cols);
        let mut next_row_verts: Vec<usize> = Vec::with_capacity(cols + 1);
        for (col_i, &(cur_q, cur_rot)) in cur_row_quads.iter().enumerate() {
            let tr = cur_rot[2];
            let tl = cur_rot[3];
            let key = if tr < tl { (tr, tl) } else { (tl, tr) };
            let entries = quad_edge_map.get(&key)?;
            if entries.len() != 2 {
                return None;
            }
            let up_q = if entries[0].0 == cur_q {
                entries[1].0
            } else {
                entries[0].0
            };
            if visited_quad[up_q] {
                return None;
            }
            let up_rot = rotate_quad_to_start(quads[up_q], tl)?;
            if up_rot[1] != tr {
                return None;
            }
            visited_quad[up_q] = true;
            let next_tl = up_rot[3];
            let next_tr = up_rot[2];
            if col_i == 0 {
                next_row_verts.push(next_tl);
                next_row_verts.push(next_tr);
            } else {
                if next_tl != *next_row_verts.last()? {
                    return None;
                }
                next_row_verts.push(next_tr);
            }
            next_row_quads.push((up_q, up_rot));
        }

        grid.push(next_row_verts);
        cur_row_quads = next_row_quads;
        if grid.len() > quad_count + 1 {
            return None;
        }
    }

    let rows = grid.len().checked_sub(1)?;
    if cols == 0
        || rows == 0
        || cols * rows != quad_count
        || (cols + 1) * (rows + 1) != quad_vert_count
    {
        return None;
    }
    if !visited_quad.iter().all(|&seen| seen) {
        return None;
    }

    let mut visited_vert = vec![false; vert_count];
    for row_verts in &grid {
        if row_verts.len() != cols + 1 {
            return None;
        }
        for &v in row_verts {
            if visited_vert[v] {
                return None;
            }
            visited_vert[v] = true;
        }
    }
    if visited_vert != used_in_quad {
        return None;
    }

    let dist3 = |a: usize, b: usize| -> f64 {
        norm_sq3(sub3(
            chart.disk.local_positions[b],
            chart.disk.local_positions[a],
        ))
        .sqrt()
    };

    let mut u_coords = vec![0.0f64; cols + 1];
    for col_i in 0..cols {
        let mut sum_len = 0.0f64;
        for row_j in 0..=rows {
            sum_len += dist3(grid[row_j][col_i], grid[row_j][col_i + 1]);
        }
        let avg_len = (sum_len / (rows + 1) as f64).max(1e-9);
        u_coords[col_i + 1] = u_coords[col_i] + avg_len;
    }
    let mut v_coords = vec![0.0f64; rows + 1];
    for row_j in 0..rows {
        let mut sum_len = 0.0f64;
        for col_i in 0..=cols {
            sum_len += dist3(grid[row_j][col_i], grid[row_j + 1][col_i]);
        }
        let avg_len = (sum_len / (cols + 1) as f64).max(1e-9);
        v_coords[row_j + 1] = v_coords[row_j] + avg_len;
    }

    let u_total = u_coords[cols];
    let v_total = v_coords[rows];
    if !(u_total > 1e-12 && v_total > 1e-12 && u_total.is_finite() && v_total.is_finite()) {
        return None;
    }

    let mut uvs = vec![[0.0, 0.0]; vert_count];
    let mut uv_placed = vec![false; vert_count];
    for row_j in 0..=rows {
        for col_i in 0..=cols {
            let v = grid[row_j][col_i];
            uvs[v] = [u_coords[col_i], v_coords[row_j]];
            uv_placed[v] = true;
        }
    }

    let quad_signed_total: f64 = quad_tri_indices
        .iter()
        .map(|&fi| signed_uv_area(&uvs, chart.disk.local_faces[fi]))
        .sum();
    if quad_signed_total < 0.0 {
        for &v in grid.iter().flatten() {
            uvs[v][1] = v_total - uvs[v][1];
        }
    }

    // Place any end-cap triangles isometrically onto the outward side of the rectified spine.
    if !tri_caps.is_empty() {
        for _pass in 0..=tri_caps.len() {
            let mut tip_sum: HashMap<usize, ([f64; 2], usize)> = HashMap::default();
            let mut any_unplaced = false;

            for &tri in &tri_caps {
                let p_count = tri.iter().filter(|&&v| uv_placed[v]).count();
                if p_count == 3 {
                    continue;
                }
                if p_count != 2 {
                    any_unplaced = true;
                    continue;
                }
                let mut unplaced_slot = 0usize;
                for k in 0..3 {
                    if !uv_placed[tri[k]] {
                        unplaced_slot = k;
                        break;
                    }
                }
                let vc = tri[unplaced_slot];
                let va = tri[(unplaced_slot + 1) % 3];
                let vb = tri[(unplaced_slot + 2) % 3];

                let p_a = chart.disk.local_positions[va];
                let p_b = chart.disk.local_positions[vb];
                let p_c = chart.disk.local_positions[vc];
                let e_ab = sub3(p_b, p_a);
                let len_ab = norm_sq3(e_ab).sqrt();
                if len_ab <= 1e-12 {
                    return None;
                }
                let ac = sub3(p_c, p_a);
                let proj = dot3(ac, e_ab) / len_ab;
                let perp = (norm_sq3(ac) - proj * proj).max(0.0).sqrt();

                let ua = uvs[va];
                let ub = uvs[vb];
                let u_edge = [ub[0] - ua[0], ub[1] - ua[1]];
                let u_len = (u_edge[0] * u_edge[0] + u_edge[1] * u_edge[1]).sqrt();
                if u_len <= 1e-12 {
                    return None;
                }
                let ux = [u_edge[0] / u_len, u_edge[1] / u_len];
                let uy = [-ux[1], ux[0]];
                let cand = [
                    ua[0] + ux[0] * proj + uy[0] * perp,
                    ua[1] + ux[1] * proj + uy[1] * perp,
                ];
                let entry = tip_sum.entry(vc).or_insert(([0.0, 0.0], 0));
                entry.0[0] += cand[0];
                entry.0[1] += cand[1];
                entry.1 += 1;
            }

            if tip_sum.is_empty() {
                if any_unplaced {
                    return None;
                }
                break;
            }
            for (v, (sum_uv, cnt)) in tip_sum {
                uvs[v] = [sum_uv[0] / cnt as f64, sum_uv[1] / cnt as f64];
                uv_placed[v] = true;
            }
        }
    }

    if !uv_placed.iter().all(|&p| p) {
        return None;
    }

    let frames = build_tri_frames(&chart.disk.local_positions, &chart.disk.local_faces);
    let total_3d_area: f64 = frames.iter().map(|frame| frame.area_3d).sum();
    let mut rectified = finalize_chart_metrics(&chart.disk, uvs, &frames, total_3d_area);

    if rectified.has_defects
        || !rectified.sym_dirichlet_mean.is_finite()
        || !rectified.sym_dirichlet_p95.is_finite()
    {
        return None;
    }

    let tol = straighten_tolerance.clamp(2.0, 12.0);
    let rel_mult = (tol / 2.33).max(1.35);
    let max_sd_mean = tol.min(chart.sym_dirichlet_mean.max(2.0) * rel_mult);
    let max_sd_p95 = (tol * 2.3).max(8.0).max(chart.sym_dirichlet_p95.max(2.0) * 1.6);
    if rectified.sym_dirichlet_mean > max_sd_mean || rectified.sym_dirichlet_p95 > max_sd_p95 {
        return None;
    }

    rectified.axis_aligned = true;
    Some(rectified)
}

fn try_isometric_strip_unfold(disk: &ChartDisk, frames: &[TriFrame]) -> Option<Vec<[f64; 2]>> {
    let vert_count = disk.local_positions.len();
    let face_count = disk.local_faces.len();
    if face_count < 2 {
        return None;
    }

    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    for (fi, face) in disk.local_faces.iter().enumerate() {
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let mut uvs = vec![[0.0, 0.0]; vert_count];
    let mut placed_vert = vec![false; vert_count];
    let mut placed_face = vec![false; face_count];

    let seed = 0usize;
    let f0 = disk.local_faces[seed];
    let flat0 = flatten_triangle_2d(
        disk.local_positions[f0[0]],
        disk.local_positions[f0[1]],
        disk.local_positions[f0[2]],
    );
    uvs[f0[0]] = flat0[0];
    uvs[f0[1]] = flat0[1];
    uvs[f0[2]] = flat0[2];
    placed_vert[f0[0]] = true;
    placed_vert[f0[1]] = true;
    placed_vert[f0[2]] = true;
    placed_face[seed] = true;

    let mut queue = VecDeque::new();
    queue.push_back(seed);

    while let Some(cur_f) = queue.pop_front() {
        let face = disk.local_faces[cur_f];
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            let Some(inc) = edge_faces.get(&key) else {
                continue;
            };
            for &nxt_f in inc {
                if placed_face[nxt_f] {
                    continue;
                }
                let nface = disk.local_faces[nxt_f];
                let mut vc_opt = None;
                for &v in &nface {
                    if v != va && v != vb {
                        vc_opt = Some(v);
                        break;
                    }
                }
                let Some(vc) = vc_opt else {
                    continue;
                };
                if placed_vert[vc] {
                    return None;
                }
                let p_a = disk.local_positions[va];
                let p_b = disk.local_positions[vb];
                let p_c = disk.local_positions[vc];
                let edge_vec = sub3(p_b, p_a);
                let edge_len = norm_sq3(edge_vec).sqrt();
                if edge_len <= 1e-12 {
                    return None;
                }
                let ac_vec = sub3(p_c, p_a);
                let proj = dot3(ac_vec, edge_vec) / edge_len;
                let perp_sq = (norm_sq3(ac_vec) - proj * proj).max(0.0);
                let perp = perp_sq.sqrt();

                let ua = uvs[va];
                let ub = uvs[vb];
                let u_edge = [ub[0] - ua[0], ub[1] - ua[1]];
                let u_len = (u_edge[0] * u_edge[0] + u_edge[1] * u_edge[1]).sqrt();
                if u_len <= 1e-12 {
                    return None;
                }
                let ux = [u_edge[0] / u_len, u_edge[1] / u_len];
                let uy = [-ux[1], ux[0]];

                let mut sign = 1.0f64;
                for k in 0..3 {
                    if nface[k] == va && nface[(k + 1) % 3] == vb {
                        sign = 1.0;
                        break;
                    }
                    if nface[k] == vb && nface[(k + 1) % 3] == va {
                        sign = -1.0;
                        break;
                    }
                }
                uvs[vc] = [
                    ua[0] + ux[0] * proj + uy[0] * (perp * sign),
                    ua[1] + ux[1] * proj + uy[1] * (perp * sign),
                ];
                if frames[nxt_f].area_3d > 1e-12 && signed_uv_area(&uvs, nface) <= 1e-12 {
                    return None;
                }
                placed_vert[vc] = true;
                placed_face[nxt_f] = true;
                queue.push_back(nxt_f);
            }
        }
    }

    if !placed_face.iter().all(|&p_flag| p_flag) {
        return None;
    }

    for i in 0..face_count {
        for j in (i + 1)..face_count {
            let fa = disk.local_faces[i];
            let fb = disk.local_faces[j];
            if fa.iter().any(|va| fb.contains(va)) {
                continue;
            }
            if triangles_overlap_2d(
                [uvs[fa[0]], uvs[fa[1]], uvs[fa[2]]],
                [uvs[fb[0]], uvs[fb[1]], uvs[fb[2]]],
            ) {
                return None;
            }
        }
    }
    Some(uvs)
}

fn triangles_overlap_2d(tri_a: [[f64; 2]; 3], tri_b: [[f64; 2]; 3]) -> bool {
    let min_ax = tri_a[0][0].min(tri_a[1][0]).min(tri_a[2][0]);
    let max_ax = tri_a[0][0].max(tri_a[1][0]).max(tri_a[2][0]);
    let min_ay = tri_a[0][1].min(tri_a[1][1]).min(tri_a[2][1]);
    let max_ay = tri_a[0][1].max(tri_a[1][1]).max(tri_a[2][1]);
    let min_bx = tri_b[0][0].min(tri_b[1][0]).min(tri_b[2][0]);
    let max_bx = tri_b[0][0].max(tri_b[1][0]).max(tri_b[2][0]);
    let min_by = tri_b[0][1].min(tri_b[1][1]).min(tri_b[2][1]);
    let max_by = tri_b[0][1].max(tri_b[1][1]).max(tri_b[2][1]);
    if max_ax < min_bx || max_bx < min_ax || max_ay < min_by || max_by < min_ay {
        return false;
    }
    let cent_a = [
        (tri_a[0][0] + tri_a[1][0] + tri_a[2][0]) / 3.0,
        (tri_a[0][1] + tri_a[1][1] + tri_a[2][1]) / 3.0,
    ];
    let cent_b = [
        (tri_b[0][0] + tri_b[1][0] + tri_b[2][0]) / 3.0,
        (tri_b[0][1] + tri_b[1][1] + tri_b[2][1]) / 3.0,
    ];
    point_in_tri_2d(cent_a, tri_b)
        || point_in_tri_2d(cent_b, tri_a)
        || tri_a.iter().any(|&pt| point_in_tri_2d(pt, tri_b))
        || tri_b.iter().any(|&pt| point_in_tri_2d(pt, tri_a))
}

fn point_in_tri_2d(pt: [f64; 2], tri: [[f64; 2]; 3]) -> bool {
    let sign = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| -> f64 {
        (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    };
    let d1 = sign(pt, tri[0], tri[1]);
    let d2 = sign(pt, tri[1], tri[2]);
    let d3 = sign(pt, tri[2], tri[0]);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

fn flatten_triangle_2d(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [[f64; 2]; 3] {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let l1 = norm_sq3(e1).sqrt();
    if l1 <= 1e-12 {
        return [[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6]];
    }
    let x_hat = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    let cross = cross3(e1, e2);
    let twice_area = norm_sq3(cross).sqrt();
    let x2 = dot3(e2, x_hat);
    let y2 = twice_area / l1;
    [[0.0, 0.0], [l1, 0.0], [x2, y2]]
}

fn build_tri_frames(positions: &[[f64; 3]], faces: &[[usize; 3]]) -> Vec<TriFrame> {
    faces
        .iter()
        .map(|face| {
            let p0 = positions[face[0]];
            let p1 = positions[face[1]];
            let p2 = positions[face[2]];
            let pts2 = flatten_triangle_2d(p0, p1, p2);
            let m00 = pts2[1][0];
            let m01 = pts2[2][0];
            let m11 = pts2[2][1];
            let det = m00 * m11;
            let area_3d = 0.5 * det.abs();
            if area_3d <= 1e-12 {
                TriFrame {
                    dm_inv: [[0.0, 0.0], [0.0, 0.0]],
                    area_3d: 0.0,
                    grad: [[0.0, 0.0]; 3],
                }
            } else {
                let dm_inv = [[1.0 / m00, -m01 / det], [0.0, 1.0 / m11]];
                let g1 = [dm_inv[0][0], dm_inv[0][1]];
                let g2 = [dm_inv[1][0], dm_inv[1][1]];
                let g0 = [-(g1[0] + g2[0]), -(g1[1] + g2[1])];
                TriFrame {
                    dm_inv,
                    area_3d,
                    grad: [g0, g1, g2],
                }
            }
        })
        .collect()
}

#[inline]
fn signed_uv_area(uvs: &[[f64; 2]], face: [usize; 3]) -> f64 {
    let q0 = uvs[face[0]];
    let q1 = uvs[face[1]];
    let q2 = uvs[face[2]];
    0.5 * ((q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1]))
}

#[inline]
fn compute_jacobian(uvs: &[[f64; 2]], face: &[usize; 3], frame: &TriFrame) -> [[f64; 2]; 2] {
    let q0 = uvs[face[0]];
    let q1 = uvs[face[1]];
    let q2 = uvs[face[2]];
    let ds = [[q1[0] - q0[0], q2[0] - q0[0]], [q1[1] - q0[1], q2[1] - q0[1]]];
    [
        [
            ds[0][0] * frame.dm_inv[0][0] + ds[0][1] * frame.dm_inv[1][0],
            ds[0][0] * frame.dm_inv[0][1] + ds[0][1] * frame.dm_inv[1][1],
        ],
        [
            ds[1][0] * frame.dm_inv[0][0] + ds[1][1] * frame.dm_inv[1][0],
            ds[1][0] * frame.dm_inv[0][1] + ds[1][1] * frame.dm_inv[1][1],
        ],
    ]
}

#[inline]
fn closest_rotation_2x2(mat: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let a00 = mat[0][0] + mat[1][1];
    let a10 = mat[1][0] - mat[0][1];
    let norm = (a00 * a00 + a10 * a10).sqrt();
    if norm <= 1e-12 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    let cos_t = a00 / norm;
    let sin_t = a10 / norm;
    [[cos_t, -sin_t], [sin_t, cos_t]]
}

#[inline]
fn triangle_svd_and_sd(uvs: &[[f64; 2]], face: &[usize; 3], frame: &TriFrame) -> ([f64; 2], f64) {
    let jac = compute_jacobian(uvs, face, frame);
    let frob_sq =
        jac[0][0] * jac[0][0] + jac[0][1] * jac[0][1] + jac[1][0] * jac[1][0] + jac[1][1] * jac[1][1];
    let det = (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]).abs().max(1e-10);
    let disc = (frob_sq * frob_sq - 4.0 * det * det).max(0.0).sqrt();
    let s1_sq = 0.5 * (frob_sq + disc);
    let s2_sq = (det * det / s1_sq.max(1e-14)).max(1e-12);
    let sd = 0.5 * (s1_sq + 1.0 / s1_sq.max(1e-12) + s2_sq + 1.0 / s2_sq.max(1e-12));
    ([s1_sq.sqrt(), s2_sq.sqrt()], sd)
}

fn split_charts_to_target(
    mesh: &PreparedMesh,
    charts: &mut Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    hard_crease_opt: Option<f64>,
) -> usize {
    let target = config.target_islands;
    if target < 2 || charts.len() >= target {
        return 0;
    }

    let empty_seeds: HashSet<usize> = HashSet::default();
    let mut unsplitable: HashSet<usize> = HashSet::default();
    let mut splits_done = 0usize;

    while charts.len() < target {
        let mut best_idx: Option<usize> = None;
        let mut best_score = -1.0f64;

        for (idx, chart) in charts.iter().enumerate() {
            if unsplitable.contains(&idx) || chart.disk.global_faces.len() < 2 {
                continue;
            }
            let mut poly_ids: HashSet<u32> = HashSet::default();
            for &gf in &chart.disk.global_faces {
                poly_ids.insert(mesh.face_groups[gf]);
            }
            if poly_ids.len() < 2 {
                continue;
            }
            let base = chart.area_3d.max(1e-12) * chart.sym_dirichlet_mean.max(1.0);
            let score = if config.split_balance >= 0.5 {
                (poly_ids.len() as f64) * 1000.0 + base
            } else {
                base
            };
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        let Some(idx) = best_idx else {
            break;
        };

        let remaining = (target - charts.len() + 1).max(2);
        let raw_ratio = config.split_ratio.clamp(0.1, 0.9);
        let step_ratio = if target == 2 || (raw_ratio - 0.5).abs() >= 0.05 {
            raw_ratio
        } else {
            (1.0 / (remaining as f64)).clamp(0.1, 0.9)
        };

        let balanced = find_balanced_quad_loop_split(
            mesh,
            &charts[idx],
            cut_costs,
            config,
            quad_ctx,
            step_ratio,
        );

        let (mut part_a, mut part_b, turn_frac) = if let Some(res) = balanced {
            res
        } else {
            let fallback = if config.organic_mode {
                if let Some((qg, sym)) = quad_ctx {
                    split_distorted_chart_organic(mesh, &charts[idx], qg, sym, cut_costs, 1)
                        .or_else(|| split_distorted_chart(mesh, &charts[idx], cut_costs))
                        .or_else(|| bisect_chart_by_longest_axis(mesh, &charts[idx]))
                } else {
                    split_distorted_chart(mesh, &charts[idx], cut_costs)
                        .or_else(|| bisect_chart_by_longest_axis(mesh, &charts[idx]))
                }
            } else {
                split_distorted_chart(mesh, &charts[idx], cut_costs)
                    .or_else(|| bisect_chart_by_longest_axis(mesh, &charts[idx]))
            };
            let Some((pa, pb)) = fallback else {
                unsplitable.insert(idx);
                continue;
            };
            (pa, pb, 0.25)
        };

        if part_a.is_empty() || part_b.is_empty() {
            unsplitable.insert(idx);
            continue;
        }

        if quad_ctx.is_some() && turn_frac > 0.01 && part_a.len() + part_b.len() >= 4 {
            let poly_count_of = |faces_list: &[usize]| -> usize {
                faces_list
                    .iter()
                    .map(|&gf| mesh.face_groups[gf])
                    .collect::<HashSet<u32>>()
                    .len()
            };
            let orig_pa = poly_count_of(&part_a);
            let orig_pb = poly_count_of(&part_b);
            let orig_tot = (orig_pa + orig_pb).max(1) as f64;
            let orig_err = ((orig_pa as f64 / orig_tot) - step_ratio)
                .abs()
                .min(((orig_pb as f64 / orig_tot) - step_ratio).abs());

            let mut local_chart = vec![usize::MAX; mesh.faces.len()];
            for &f in &part_a {
                local_chart[f] = 0;
            }
            for &f in &part_b {
                local_chart[f] = 1;
            }
            straighten_chart_seams_with_organic(mesh, &mut local_chart, cut_costs, config, quad_ctx);
            let mut next_a = Vec::new();
            let mut next_b = Vec::new();
            for &f in &charts[idx].disk.global_faces {
                if local_chart[f] == 0 {
                    next_a.push(f);
                } else if local_chart[f] == 1 {
                    next_b.push(f);
                }
            }
            if !next_a.is_empty() && !next_b.is_empty() {
                let new_pa = poly_count_of(&next_a);
                let new_pb = poly_count_of(&next_b);
                let new_tot = (new_pa + new_pb).max(1) as f64;
                let new_err = ((new_pa as f64 / new_tot) - step_ratio)
                    .abs()
                    .min(((new_pb as f64 / new_tot) - step_ratio).abs());
                if new_err <= orig_err + 0.04 {
                    part_a = next_a;
                    part_b = next_b;
                }
            }
        }

        let split_ctx = if config.organic_mode { None } else { quad_ctx };
        let disks_a = cut_group_to_disks_with_quad_loops(
            mesh,
            &part_a,
            cut_costs,
            &empty_seeds,
            1,
            split_ctx,
            hard_crease_opt,
        );
        let disks_b = cut_group_to_disks_with_quad_loops(
            mesh,
            &part_b,
            cut_costs,
            &empty_seeds,
            1,
            split_ctx,
            hard_crease_opt,
        );

        let mut new_charts = Vec::new();
        for disk in disks_a.into_iter().chain(disks_b.into_iter()) {
            let mut pc = parameterize_single_disk_with_iters(&disk, config.slim_iters);
            if pc.has_defects {
                let guarded =
                    parameterize_single_disk_guarded_with_iters(&disk, config.slim_iters);
                if !guarded.has_defects {
                    pc = guarded;
                }
            }
            new_charts.push(pc);
        }

        if new_charts.len() < 2 {
            unsplitable.insert(idx);
            continue;
        }

        charts.swap_remove(idx);
        unsplitable.clear();
        charts.extend(new_charts);
        splits_done += 1;
    }

    splits_done
}

fn chart_uv_world_axes(chart: &ParameterizedChart) -> ([f64; 3], [f64; 3]) {
    let mut du_acc = [0.0f64; 3];
    let mut dv_acc = [0.0f64; 3];
    for tri in &chart.disk.local_faces {
        let p0 = chart.disk.local_positions[tri[0]];
        let p1 = chart.disk.local_positions[tri[1]];
        let p2 = chart.disk.local_positions[tri[2]];
        let u0 = chart.uvs[tri[0]];
        let u1 = chart.uvs[tri[1]];
        let u2 = chart.uvs[tri[2]];
        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let area = 0.5 * norm_sq3(cross3(e1, e2)).sqrt();
        if area <= 1e-12 {
            continue;
        }
        let du1 = u1[0] - u0[0];
        let dv1 = u1[1] - u0[1];
        let du2 = u2[0] - u0[0];
        let dv2 = u2[1] - u0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() > 1e-10 {
            let dp_du = sub3(
                [e1[0] * dv2 / det, e1[1] * dv2 / det, e1[2] * dv2 / det],
                [e2[0] * dv1 / det, e2[1] * dv1 / det, e2[2] * dv1 / det],
            );
            let dp_dv = sub3(
                [e2[0] * du1 / det, e2[1] * du1 / det, e2[2] * du1 / det],
                [e1[0] * du2 / det, e1[1] * du2 / det, e1[2] * du2 / det],
            );
            for k in 0..3 {
                du_acc[k] += dp_du[k] * area;
                dv_acc[k] += dp_dv[k] * area;
            }
        }
    }
    let norm_or = |v: [f64; 3], fallback: [f64; 3]| -> [f64; 3] {
        let l = norm_sq3(v).sqrt();
        if l > 1e-10 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            fallback
        }
    };
    (norm_or(du_acc, [1.0, 0.0, 0.0]), norm_or(dv_acc, [0.0, 1.0, 0.0]))
}

fn find_balanced_quad_loop_split(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    cut_costs: &[f64],
    config: &UnwrapConfig,
    quad_ctx: Option<(&QuadLoopGraph, &XSymmetryMap)>,
    step_ratio: f64,
) -> Option<(Vec<usize>, Vec<usize>, f64)> {
    let mut poly_slots: HashMap<u32, usize> = HashMap::default();
    let mut poly_members: Vec<Vec<usize>> = Vec::new();
    for &gf in &chart.disk.global_faces {
        let gid = mesh.face_groups[gf];
        if let Some(&slot) = poly_slots.get(&gid) {
            poly_members[slot].push(gf);
        } else {
            let slot = poly_members.len();
            poly_slots.insert(gid, slot);
            poly_members.push(vec![gf]);
        }
    }
    let total_polys = poly_members.len();
    if total_polys < 2 {
        return None;
    }

    let chart_face_set: HashSet<usize> = chart.disk.global_faces.iter().copied().collect();
    let mut poly_edge_map: Vec<HashMap<usize, Vec<usize>>> = vec![HashMap::default(); total_polys];
    let mut interior_edge_slots: HashMap<usize, (usize, usize)> = HashMap::default();
    let mut boundary_verts: HashSet<usize> = HashSet::default();

    for &gf in &chart.disk.global_faces {
        let sa = poly_slots[&mesh.face_groups[gf]];
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[gf][corner];
            let edge = &mesh.edges[eid];
            let is_internal = mesh.face_neighbors[gf][corner]
                .is_some_and(|nbr| chart_face_set.contains(&nbr) && !edge.is_forced_seam);
            if is_internal {
                let nbr = mesh.face_neighbors[gf][corner].unwrap();
                let sb = poly_slots[&mesh.face_groups[nbr]];
                if sa != sb && !edge.is_locked_interior {
                    poly_edge_map[sa].entry(sb).or_default().push(eid);
                    interior_edge_slots.insert(eid, (sa.min(sb), sa.max(sb)));
                }
            } else {
                boundary_verts.insert(mesh.faces[gf][corner]);
                boundary_verts.insert(mesh.faces[gf][(corner + 1) % 3]);
            }
        }
    }

    let mut poly_adj: Vec<Vec<(usize, Vec<usize>)>> = vec![Vec::new(); total_polys];
    for (sa, map) in poly_edge_map.into_iter().enumerate() {
        let mut items: Vec<(usize, Vec<usize>)> = map.into_iter().collect();
        for (_, eids) in &mut items {
            eids.sort_unstable();
            eids.dedup();
        }
        items.sort_unstable_by_key(|(sb, _)| *sb);
        poly_adj[sa] = items;
    }

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(total_polys);
    for members in &poly_members {
        let mut c = [0.0f64; 3];
        let mut cnt = 0usize;
        for &gf in members {
            for &v in &mesh.faces[gf] {
                let p = mesh.positions[v];
                for k in 0..3 {
                    min_p[k] = min_p[k].min(p[k]);
                    max_p[k] = max_p[k].max(p[k]);
                    c[k] += p[k];
                }
                cnt += 1;
            }
        }
        let inv = 1.0 / (cnt.max(1) as f64);
        centroids.push([c[0] * inv, c[1] * inv, c[2] * inv]);
    }

    let spans = [
        (max_p[0] - min_p[0], [1.0, 0.0, 0.0]),
        (max_p[1] - min_p[1], [0.0, 1.0, 0.0]),
        (max_p[2] - min_p[2], [0.0, 0.0, 1.0]),
    ];
    let mut axis_order = spans;
    axis_order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let longest_axis = axis_order[0].1;
    let second_axis = axis_order[1].1;

    let (uv_u_axis, uv_v_axis) = chart_uv_world_axes(chart);
    let directional = config.split_direction == 1 || config.split_direction == 2;
    let primary_axis = match config.split_direction {
        1 => uv_v_axis, // HORIZONTAL cut runs along U, separating polygons along V
        2 => uv_u_axis, // VERTICAL cut runs along V, separating polygons along U
        _ => longest_axis,
    };

    let local_qg_owner;
    let qg: &QuadLoopGraph = if let Some((existing_qg, _)) = quad_ctx {
        existing_qg
    } else {
        local_qg_owner = QuadLoopGraph::build_with_turn_penalty(mesh, config.quad_loop_turn_penalty);
        &local_qg_owner
    };

    let keep_largest_local = |assign: &mut [bool], target: bool| {
        let mut seen = vec![false; total_polys];
        let mut comps: Vec<(usize, Vec<usize>)> = Vec::new();
        for start in 0..total_polys {
            if assign[start] != target || seen[start] {
                continue;
            }
            let mut q = VecDeque::new();
            let mut comp = Vec::new();
            seen[start] = true;
            q.push_back(start);
            while let Some(cur) = q.pop_front() {
                comp.push(cur);
                for &(nbr, _) in &poly_adj[cur] {
                    if assign[nbr] == target && !seen[nbr] {
                        seen[nbr] = true;
                        q.push_back(nbr);
                    }
                }
            }
            comps.push((comp.len(), comp));
        }
        if comps.len() > 1 {
            comps.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, comp) in comps.into_iter().skip(1) {
                for s in comp {
                    assign[s] = !target;
                }
            }
        }
    };

    let balance_w = config.split_balance.clamp(0.0, 1.0);
    let mut best_score = f64::INFINITY;
    let mut best_assign: Option<Vec<bool>> = None;
    let mut best_turn_frac = 0.0f64;

    let mut eval_partition = |mut assign_a: Vec<bool>, distortion_bonus: f64| {
        keep_largest_local(&mut assign_a, true);
        keep_largest_local(&mut assign_a, false);
        let poly_a = assign_a.iter().filter(|&&x| x).count();
        let poly_b = total_polys.saturating_sub(poly_a);
        if poly_a == 0 || poly_b == 0 {
            return;
        }

        let frac_a = (poly_a as f64) / (total_polys as f64);
        let ratio_err = if directional {
            (frac_a - step_ratio).abs()
        } else {
            (frac_a - step_ratio)
                .abs()
                .min((1.0 - frac_a - step_ratio).abs())
        };

        let mut cut_len = 0.0f64;
        let mut weighted_cost = 0.0f64;
        let mut has_protected = false;
        let mut vert_cut_edges: HashMap<usize, Vec<usize>> = HashMap::default();
        for sa in 0..total_polys {
            if !assign_a[sa] {
                continue;
            }
            for &(sb, ref eids) in &poly_adj[sa] {
                if !assign_a[sb] {
                    for &eid in eids {
                        let edge = &mesh.edges[eid];
                        let elen = edge.length.max(1e-8);
                        cut_len += elen;
                        weighted_cost += cut_costs[eid];
                        if edge.seam_cost_mult >= 20.0 {
                            has_protected = true;
                        }
                        vert_cut_edges.entry(edge.vertex_a).or_default().push(eid);
                        vert_cut_edges.entry(edge.vertex_b).or_default().push(eid);
                    }
                }
            }
        }

        let mut straight_cnt = 0usize;
        let mut junc_cnt = 0usize;
        for (&v, es) in &vert_cut_edges {
            if es.len() == 2 {
                junc_cnt += 1;
                if qg.opposite_edge(v, es[0]) == Some(es[1]) {
                    straight_cnt += 1;
                }
            } else if es.len() > 2 {
                junc_cnt += 1;
            }
        }
        let turn_frac = if junc_cnt > 0 {
            1.0 - (straight_cnt as f64 / junc_cnt as f64)
        } else {
            0.0
        };

        let mut ca = [0.0f64; 3];
        let mut cb = [0.0f64; 3];
        for s in 0..total_polys {
            let dst = if assign_a[s] { &mut ca } else { &mut cb };
            for k in 0..3 {
                dst[k] += centroids[s][k];
            }
        }
        for k in 0..3 {
            ca[k] /= poly_a as f64;
            cb[k] /= poly_b as f64;
        }
        let delta_c = crate::mesh::normalize3(sub3(cb, ca)).0;
        let dir_pen = if directional {
            let d = dot3(delta_c, primary_axis);
            4.0 * (1.0 - d.abs()) + if d < 0.0 { 0.35 } else { 0.0 }
        } else {
            0.5 * (1.0 - dot3(delta_c, longest_axis).abs())
        };

        let mean_cost = (weighted_cost / cut_len.max(1e-8)).clamp(0.0, 200.0);
        let prot_pen = if has_protected { 500.0 } else { 0.0 };
        let score = balance_w * 24.0 * ratio_err
            + 2.5 * turn_frac
            + (1.0 - 0.65 * balance_w) * mean_cost
            + prot_pen
            + dir_pen
            + distortion_bonus;

        if score < best_score {
            best_score = score;
            best_assign = Some(assign_a);
            best_turn_frac = turn_frac;
        }
    };

    // (a) Pure valence-4 quad-loop chords across the chart.
    let mut interior_vert_edges: HashMap<usize, Vec<usize>> = HashMap::default();
    for &eid in interior_edge_slots.keys() {
        let e = &mesh.edges[eid];
        interior_vert_edges.entry(e.vertex_a).or_default().push(eid);
        interior_vert_edges.entry(e.vertex_b).or_default().push(eid);
    }

    let mut seen_chords: HashSet<Vec<usize>> = HashSet::default();
    let mut bnd_seeds: Vec<usize> = boundary_verts.iter().copied().collect();
    bnd_seeds.sort_unstable();
    for start_v in bnd_seeds {
        let Some(outs) = interior_vert_edges.get(&start_v) else {
            continue;
        };
        for &first_eid in outs {
            let mut chord = vec![first_eid];
            let e0 = &mesh.edges[first_eid];
            let mut cur_v = if e0.vertex_a == start_v {
                e0.vertex_b
            } else {
                e0.vertex_a
            };
            let mut cur_eid = first_eid;
            let mut visited_edges: HashSet<usize> = [first_eid].into_iter().collect();
            while !boundary_verts.contains(&cur_v) {
                let Some(nxt_eid) = qg.opposite_edge(cur_v, cur_eid) else {
                    break;
                };
                if !interior_edge_slots.contains_key(&nxt_eid) || !visited_edges.insert(nxt_eid) {
                    break;
                }
                chord.push(nxt_eid);
                let ne = &mesh.edges[nxt_eid];
                cur_v = if ne.vertex_a == cur_v {
                    ne.vertex_b
                } else {
                    ne.vertex_a
                };
                cur_eid = nxt_eid;
            }
            if !boundary_verts.contains(&cur_v) || chord.is_empty() {
                continue;
            }
            let mut sig = chord.clone();
            sig.sort_unstable();
            if !seen_chords.insert(sig) {
                continue;
            }

            let chord_set: HashSet<usize> = chord.into_iter().collect();
            let mut seen_p = vec![false; total_polys];
            let mut comp_a = Vec::new();
            let mut q = VecDeque::new();
            seen_p[0] = true;
            q.push_back(0usize);
            while let Some(u) = q.pop_front() {
                comp_a.push(u);
                for &(nbr, ref eids) in &poly_adj[u] {
                    if !seen_p[nbr] && !eids.iter().any(|eid| chord_set.contains(eid)) {
                        seen_p[nbr] = true;
                        q.push_back(nbr);
                    }
                }
            }
            if comp_a.len() < total_polys {
                let mut assign = vec![false; total_polys];
                for s in comp_a {
                    assign[s] = true;
                }
                eval_partition(assign, 0.0);
            }
        }
    }

    // (b) Guided axis-sweep quantile cuts.
    let sweep_axes: Vec<[f64; 3]> = if directional {
        vec![primary_axis]
    } else {
        vec![longest_axis, second_axis]
    };
    for axis in sweep_axes {
        let mut order: Vec<usize> = (0..total_polys).collect();
        order.sort_by(|&a, &b| {
            dot3(centroids[a], axis)
                .partial_cmp(&dot3(centroids[b], axis))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut k_cands: Vec<usize> = Vec::new();
        let k_main = ((total_polys as f64) * step_ratio)
            .round()
            .clamp(1.0, (total_polys - 1) as f64) as usize;
        for delta in -2isize..=2isize {
            let k = (k_main as isize + delta).clamp(1, (total_polys - 1) as isize) as usize;
            k_cands.push(k);
        }
        if !directional && (step_ratio - 0.5).abs() > 0.04 {
            let k_alt = ((total_polys as f64) * (1.0 - step_ratio))
                .round()
                .clamp(1.0, (total_polys - 1) as f64) as usize;
            for delta in -1isize..=1isize {
                let k = (k_alt as isize + delta).clamp(1, (total_polys - 1) as isize) as usize;
                k_cands.push(k);
            }
        }
        k_cands.sort_unstable();
        k_cands.dedup();
        for k in k_cands {
            let mut assign = vec![false; total_polys];
            for &s in &order[..k] {
                assign[s] = true;
            }
            eval_partition(assign, 0.0);
        }
    }

    // (c) Include distortion-guided Voronoi/organic candidate.
    let dist_cand = if config.organic_mode {
        quad_ctx.and_then(|(q_ref, sym)| {
            split_distorted_chart_organic(mesh, chart, q_ref, sym, cut_costs, 1)
        })
    } else {
        None
    }
    .or_else(|| split_distorted_chart(mesh, chart, cut_costs));
    if let Some((da, _db)) = dist_cand {
        let mut assign = vec![false; total_polys];
        for &gf in &da {
            if let Some(&slot) = poly_slots.get(&mesh.face_groups[gf]) {
                assign[slot] = true;
            }
        }
        let dist_bonus = if config.split_direction == 3 { -0.8 } else { 0.0 };
        eval_partition(assign, dist_bonus);
    }

    let assign_a = best_assign?;
    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    for (slot, members) in poly_members.iter().enumerate() {
        if assign_a[slot] {
            part_a.extend_from_slice(members);
        } else {
            part_b.extend_from_slice(members);
        }
    }
    if part_a.is_empty() || part_b.is_empty() {
        None
    } else {
        Some((part_a, part_b, best_turn_frac))
    }
}

fn bisect_chart_by_longest_axis(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut poly_slots: HashMap<u32, usize> = HashMap::default();
    let mut poly_members: Vec<Vec<usize>> = Vec::new();
    for &gf in &chart.disk.global_faces {
        let gid = mesh.face_groups[gf];
        if let Some(&slot) = poly_slots.get(&gid) {
            poly_members[slot].push(gf);
        } else {
            let slot = poly_members.len();
            poly_slots.insert(gid, slot);
            poly_members.push(vec![gf]);
        }
    }
    if poly_members.len() < 2 {
        return None;
    }

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(poly_members.len());
    for members in &poly_members {
        let mut c = [0.0f64; 3];
        let mut cnt = 0usize;
        for &gf in members {
            for &v in &mesh.faces[gf] {
                let p = mesh.positions[v];
                for k in 0..3 {
                    min_p[k] = min_p[k].min(p[k]);
                    max_p[k] = max_p[k].max(p[k]);
                    c[k] += p[k];
                }
                cnt += 1;
            }
        }
        let inv = 1.0 / (cnt.max(1) as f64);
        centroids.push([c[0] * inv, c[1] * inv, c[2] * inv]);
    }

    let spans = [max_p[0] - min_p[0], max_p[1] - min_p[1], max_p[2] - min_p[2]];
    let axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
        0
    } else if spans[1] >= spans[2] {
        1
    } else {
        2
    };

    let mut order: Vec<usize> = (0..poly_members.len()).collect();
    order.sort_by(|&a, &b| {
        centroids[a][axis]
            .partial_cmp(&centroids[b][axis])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let mid = order.len() / 2;
    let mut assign_a = vec![false; poly_members.len()];
    for &slot in &order[..mid] {
        assign_a[slot] = true;
    }

    let chart_face_set: HashSet<usize> = chart.disk.global_faces.iter().copied().collect();
    let mut poly_adj: Vec<Vec<usize>> = vec![Vec::new(); poly_members.len()];
    for &gf in &chart.disk.global_faces {
        let sa = poly_slots[&mesh.face_groups[gf]];
        for corner in 0..3 {
            if let Some(nbr) = mesh.face_neighbors[gf][corner] {
                if chart_face_set.contains(&nbr) {
                    let sb = poly_slots[&mesh.face_groups[nbr]];
                    if sa != sb && !poly_adj[sa].contains(&sb) {
                        poly_adj[sa].push(sb);
                    }
                }
            }
        }
    }

    let keep_largest = |assign: &mut [bool], target: bool| {
        let mut seen = vec![false; poly_members.len()];
        let mut comps: Vec<(usize, Vec<usize>)> = Vec::new();
        for start in 0..poly_members.len() {
            if assign[start] != target || seen[start] {
                continue;
            }
            let mut q = VecDeque::new();
            let mut comp = Vec::new();
            let mut fcount = 0usize;
            seen[start] = true;
            q.push_back(start);
            while let Some(cur) = q.pop_front() {
                comp.push(cur);
                fcount += poly_members[cur].len();
                for &nbr in &poly_adj[cur] {
                    if assign[nbr] == target && !seen[nbr] {
                        seen[nbr] = true;
                        q.push_back(nbr);
                    }
                }
            }
            comps.push((fcount, comp));
        }
        if comps.len() > 1 {
            comps.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, comp) in comps.into_iter().skip(1) {
                for s in comp {
                    assign[s] = !target;
                }
            }
        }
    };
    keep_largest(&mut assign_a, true);
    keep_largest(&mut assign_a, false);

    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    for (slot, members) in poly_members.iter().enumerate() {
        if assign_a[slot] {
            part_a.extend_from_slice(members);
        } else {
            part_b.extend_from_slice(members);
        }
    }
    if part_a.is_empty() || part_b.is_empty() {
        None
    } else {
        Some((part_a, part_b))
    }
}

#[cfg(test)]
mod tests {
    use crate::{unwrap_and_pack, MeshInput, UnwrapConfig};

    #[test]
    fn force_split_to_target_splits_quad_grid_cleanly() {
        // 4x4 vertex grid -> 3x3 quads (9 face_groups, 18 triangles)
        let mut positions = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                positions.push([x as f64, y as f64, 0.0]);
            }
        }
        let mut faces = Vec::new();
        let mut face_groups = Vec::new();
        let mut gid = 0u32;
        for y in 0..3 {
            for x in 0..3 {
                let i0 = y * 4 + x;
                let i1 = i0 + 1;
                let i2 = i0 + 5;
                let i3 = i0 + 4;
                faces.push([i0, i1, i2]);
                faces.push([i0, i2, i3]);
                face_groups.push(gid);
                face_groups.push(gid);
                gid += 1;
            }
        }
        let input = MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups,
        };
        let mut cfg = UnwrapConfig::default();
        cfg.min_island_faces = 0;
        cfg.join_islands = 0.0;
        cfg.coaxial_tube_merge = false;
        cfg.target_islands = 2;
        cfg.force_split_to_target = true;
        let (_out, stats) = unwrap_and_pack(&input, &cfg).expect("split should succeed");
        assert!(
            stats.chart_count >= 2,
            "expected >= 2 charts with force_split_to_target, got {}",
            stats.chart_count
        );
    }
}
