#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bvh::TriangleBvh;
use crate::fast_hash::HashMap;
use crate::mesh::{add3, cross3, norm_sq3, normalize3, scale3, sub3, PreparedMesh};

pub fn fibonacci_hemisphere(ray_count: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..ray_count)
        .map(|ray_index| {
            let offset = ray_index as f64 + 0.5;
            let u_frac = offset / ray_count as f64;
            let z_coord = (1.0 - u_frac).clamp(1e-6, 1.0).sqrt();
            let radius = u_frac.clamp(0.0, 1.0).sqrt();
            let phi = offset * golden_angle;
            [radius * phi.cos(), radius * phi.sin(), z_coord]
        })
        .collect()
}

pub fn compute_edge_visibility(mesh: &PreparedMesh, ray_count: usize) -> Vec<f64> {
    let bvh = TriangleBvh::build(&mesh.original_positions, &mesh.original_faces);
    let hemisphere = fibonacci_hemisphere(ray_count.max(1));

    let eval_edge = |edge: &crate::mesh::UndirectedEdge| -> f64 {
        let (normal, _) = normalize3(edge.normal);
        let reference = if normal[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let (tangent_1, _) = normalize3(cross3(normal, reference));
        let tangent_2 = cross3(normal, tangent_1);
        let origin = add3(edge.midpoint, scale3(normal, 1e-4));
        let origin_f32 = [origin[0] as f32, origin[1] as f32, origin[2] as f32];

        let mut unoccluded = 0usize;
        for sample_dir in &hemisphere {
            let world_dir = add3(
                add3(scale3(tangent_1, sample_dir[0]), scale3(tangent_2, sample_dir[1])),
                scale3(normal, sample_dir[2]),
            );
            let dir_f32 = [world_dir[0] as f32, world_dir[1] as f32, world_dir[2] as f32];
            if !bvh.intersects_any(origin_f32, dir_f32, 1e-4_f32, 4.0_f32) {
                unoccluded += 1;
            }
        }
        unoccluded as f64 / hemisphere.len() as f64
    };

    #[cfg(feature = "parallel")]
    {
        mesh.edges.par_iter().map(eval_edge).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        mesh.edges.iter().map(eval_edge).collect()
    }
}

pub fn compute_cut_costs(mesh: &PreparedMesh, visibilities: &[f64]) -> Vec<f64> {
    compute_cut_costs_weighted(mesh, visibilities, 1.0)
}

pub fn compute_cut_costs_weighted(
    mesh: &PreparedMesh,
    visibilities: &[f64],
    visibility_weight: f64,
) -> Vec<f64> {
    let w = visibility_weight.clamp(0.0, 2.0);
    mesh.edges
        .iter()
        .zip(visibilities.iter())
        .map(|(edge, &visibility)| {
            let base_len = edge.length.max(1e-6);
            if edge.is_locked_interior {
                return 1e6 * base_len;
            }
            let v = visibility.clamp(0.0, 1.0);
            let vis_factor = if w <= 1.0 {
                (1.0 - 0.70 * w) + 0.70 * w * v
            } else {
                (0.30 / w) + (1.0 - 0.30 / w) * v.powf(w)
            };
            let abs_angle = edge.signed_dihedral_deg.abs();
            let crease_factor = if edge.is_boundary || edge.is_forced_seam {
                0.05
            } else if abs_angle >= 32.0 {
                0.14
            } else if edge.signed_dihedral_deg <= -12.0 {
                0.24
            } else if abs_angle >= 18.0 {
                0.48
            } else {
                1.20
            };
            base_len * vis_factor * crease_factor * edge.seam_cost_mult
        })
        .collect()
}

/// Applies a seam-cost bonus (`0.35x`) along the mesh's local `X = 0` mirror plane (in
/// pre-normalized coordinates) and averages cut costs across symmetric left/right edge pairs.
pub fn apply_x_symmetry_seam_bias(mesh: &PreparedMesh, cut_costs: &mut [f64]) {
    if mesh.edges.is_empty() || mesh.original_positions.is_empty() {
        return;
    }

    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    for p in &mesh.original_positions {
        for axis in 0..3 {
            min_pt[axis] = min_pt[axis].min(p[axis]);
            max_pt[axis] = max_pt[axis].max(p[axis]);
        }
    }
    let x_span = (max_pt[0] - min_pt[0]).max(0.0);
    let diag = norm_sq3(sub3(max_pt, min_pt)).sqrt();
    if diag <= 1e-12 {
        return;
    }

    let plane_eps = (x_span * 1e-3).max(1e-5);
    let match_tol = (diag * 5e-3).max(1e-4);
    let match_tol_sq = match_tol * match_tol;
    let quant = match_tol.max(1e-4);

    let orig_pos = |v: usize| -> [f64; 3] {
        let orig_v = mesh.manifold_to_original.get(v).copied().unwrap_or(v);
        mesh.original_positions.get(orig_v).copied().unwrap_or(mesh.positions[v])
    };

    let mut buckets: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::default();
    for (eid, edge) in mesh.edges.iter().enumerate() {
        if edge.is_locked_interior || edge.is_forced_seam || edge.is_boundary {
            continue;
        }
        let pa = orig_pos(edge.vertex_a);
        let pb = orig_pos(edge.vertex_b);
        if pa[0].abs() <= plane_eps && pb[0].abs() <= plane_eps {
            cut_costs[eid] *= 0.35;
            continue;
        }
        let mid_x = 0.5 * (pa[0] + pb[0]);
        if mid_x.abs() <= plane_eps {
            continue;
        }
        let mid_y = 0.5 * (pa[1] + pb[1]);
        let mid_z = 0.5 * (pa[2] + pb[2]);
        let key = (
            (mid_x.abs() / quant).round() as i64,
            (mid_y / quant).round() as i64,
            (mid_z / quant).round() as i64,
        );
        buckets.entry(key).or_default().push(eid);
    }

    let mirror_x = |p: [f64; 3]| [-p[0], p[1], p[2]];
    let mut paired = vec![false; mesh.edges.len()];
    let mut bucket_keys: Vec<(i64, i64, i64)> = buckets.keys().copied().collect();
    bucket_keys.sort_unstable();

    for key in bucket_keys {
        let eids = &buckets[&key];
        for &eid_a in eids {
            if paired[eid_a] {
                continue;
            }
            let ea = &mesh.edges[eid_a];
            let pa0 = orig_pos(ea.vertex_a);
            let pa1 = orig_pos(ea.vertex_b);
            let mid_ax = 0.5 * (pa0[0] + pa1[0]);
            let ma0 = mirror_x(pa0);
            let ma1 = mirror_x(pa1);

            let mut best_match: Option<(usize, f64)> = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let nbr_key = (key.0 + dx, key.1 + dy, key.2 + dz);
                        let Some(cands) = buckets.get(&nbr_key) else {
                            continue;
                        };
                        for &eid_b in cands {
                            if eid_b == eid_a || paired[eid_b] {
                                continue;
                            }
                            let eb = &mesh.edges[eid_b];
                            let pb0 = orig_pos(eb.vertex_a);
                            let pb1 = orig_pos(eb.vertex_b);
                            let mid_bx = 0.5 * (pb0[0] + pb1[0]);
                            if mid_ax * mid_bx >= 0.0 {
                                continue;
                            }
                            let d_direct = norm_sq3(sub3(ma0, pb0)).max(norm_sq3(sub3(ma1, pb1)));
                            let d_swap = norm_sq3(sub3(ma0, pb1)).max(norm_sq3(sub3(ma1, pb0)));
                            let err_sq = d_direct.min(d_swap);
                            if err_sq <= match_tol_sq
                                && best_match.is_none_or(|b| err_sq < b.1)
                            {
                                best_match = Some((eid_b, err_sq));
                            }
                        }
                    }
                }
            }

            if let Some((eid_b, _)) = best_match {
                let avg = 0.5 * (cut_costs[eid_a] + cut_costs[eid_b]);
                cut_costs[eid_a] = avg;
                cut_costs[eid_b] = avg;
                paired[eid_a] = true;
                paired[eid_b] = true;
            }
        }
    }
}
