use std::cmp::Ordering;

use crate::fast_hash::HashSet;
use crate::mesh::{norm_sq3, sub3, PreparedMesh};
use crate::parameterize::ParameterizedChart;
use crate::{UnwrapConfig, UvOutput};

const GRID_SIZE: usize = 1024;
const WORDS_PER_ROW: usize = GRID_SIZE / 64; // 16 x u64 = 1024 bits per row
const COARSE_GRID: usize = 64; // 16x16 cell coarse blocks (64 x 64 = 1024)

#[derive(Clone)]
struct RasterMask {
    width_cells: usize,
    height_cells: usize,
    words: Vec<u64>,
    word_stride: usize,
    /// Non-zero `(row, word_col, word)` entries sorted with densest rows first for fast early-reject.
    non_zero_words: Vec<(usize, usize, u64)>,
    probe_x: usize,
    probe_y: usize,
}

#[derive(Clone)]
struct PlacedChart {
    chart_index: usize,
    tile_index: usize,
    rotation_rad: f64,
    min_x: f64,
    min_y: f64,
    offset_u: f64,
    offset_v: f64,
}

struct BoardState {
    rows: Vec<u64>,
    row_full: Vec<bool>,
    /// Coarse 64x64 block occupancy: bit `bx` is 1 iff all 16x16 cells in block `(bx, by)` are occupied.
    coarse_full: Vec<u64>,
    size_cursors: [usize; 5],
}

impl BoardState {
    fn new() -> Self {
        Self {
            rows: vec![0u64; GRID_SIZE * WORDS_PER_ROW],
            row_full: vec![false; GRID_SIZE],
            coarse_full: vec![0u64; COARSE_GRID],
            size_cursors: [0; 5],
        }
    }

    fn reset(&mut self) {
        self.rows.fill(0u64);
        self.row_full.fill(false);
        self.coarse_full.fill(0u64);
        self.size_cursors = [0; 5];
    }

    #[inline]
    fn stamp(&mut self, mask: &RasterMask, gx: usize, gy: usize) {
        let word_shift = gx >> 6;
        let bit_shift = gx & 63;
        for row in 0..mask.height_cells {
            let py = gy + row;
            let board_row = py * WORDS_PER_ROW;
            let mask_row = row * mask.word_stride;
            for word_col in 0..mask.word_stride {
                let word = mask.words[mask_row + word_col];
                if word == 0 {
                    continue;
                }
                let board_col = word_shift + word_col;
                self.rows[board_row + board_col] |= word << bit_shift;
                if bit_shift != 0 && board_col + 1 < WORDS_PER_ROW {
                    self.rows[board_row + board_col + 1] |= word >> (64 - bit_shift);
                }
            }
            if !self.row_full[py] {
                let row_slice = &self.rows[board_row..board_row + WORDS_PER_ROW];
                if row_slice.iter().all(|&word| word == u64::MAX) {
                    self.row_full[py] = true;
                }
            }
        }

        // Refresh touched 16x16 coarse blocks when stamps land.
        let by0 = gy >> 4;
        let by1 = ((gy + mask.height_cells).saturating_sub(1)) >> 4;
        let bx0 = gx >> 4;
        let bx1 = ((gx + mask.width_cells).saturating_sub(1)) >> 4;
        for block_y in by0..=by1.min(COARSE_GRID - 1) {
            for block_x in bx0..=bx1.min(COARSE_GRID - 1) {
                if (self.coarse_full[block_y] & (1u64 << block_x)) != 0 {
                    continue;
                }
                let y_start = block_y << 4;
                let word_col = block_x >> 2;
                let sub_shift = (block_x & 3) * 16;
                let block_mask = 0xFFFFu64 << sub_shift;
                let mut all_full = true;
                for row in y_start..y_start + 16 {
                    if (self.rows[row * WORDS_PER_ROW + word_col] & block_mask) != block_mask {
                        all_full = false;
                        break;
                    }
                }
                if all_full {
                    self.coarse_full[block_y] |= 1u64 << block_x;
                }
            }
        }
    }

    #[inline]
    fn fits(&self, mask: &RasterMask, gx: usize, gy: usize) -> bool {
        self.blocked_advance(mask, gx, gy) == 0
    }

    /// Returns 0 when the mask fits at `(gx, gy)`. Otherwise returns how many cells to the right
    /// are certain to collide as well, so the caller can jump past them.
    ///
    /// The jump comes from one colliding board cell: while the mask keeps a set cell over it,
    /// the placement stays blocked, so the run of set mask cells left of the hit can be skipped.
    #[inline]
    fn blocked_advance(&self, mask: &RasterMask, gx: usize, gy: usize) -> usize {
        if mask.width_cells >= 16 && mask.height_cells >= 16 {
            let block_x = (gx + 8) >> 4;
            let block_y = (gy + 8) >> 4;
            if block_x < COARSE_GRID
                && block_y < COARSE_GRID
                && (self.coarse_full[block_y] & (1u64 << block_x)) != 0
            {
                return 1;
            }
        }

        let word_shift = gx >> 6;
        let bit_shift = gx & 63;

        if bit_shift == 0 {
            for &(row, word_col, word) in &mask.non_zero_words {
                let board_row = (gy + row) * WORDS_PER_ROW;
                let hit = self.rows[board_row + word_shift + word_col] & word;
                if hit != 0 {
                    return set_run_below(word, 63 - hit.leading_zeros() as usize);
                }
            }
        } else {
            let inv_shift = 64 - bit_shift;
            for &(row, word_col, word) in &mask.non_zero_words {
                let board_row = (gy + row) * WORDS_PER_ROW;
                let board_col = word_shift + word_col;
                let lower_hit = self.rows[board_row + board_col] & (word << bit_shift);
                if lower_hit != 0 {
                    let mask_bit = 63 - lower_hit.leading_zeros() as usize - bit_shift;
                    return set_run_below(word, mask_bit);
                }
                let upper = word >> inv_shift;
                if upper != 0 && board_col + 1 < WORDS_PER_ROW {
                    let upper_hit = self.rows[board_row + board_col + 1] & upper;
                    if upper_hit != 0 {
                        let mask_bit = 63 - upper_hit.leading_zeros() as usize + inv_shift;
                        return set_run_below(word, mask_bit);
                    }
                }
            }
        }
        0
    }
}

/// Length of the run of set bits in `word` that ends at `bit` and extends toward bit 0.
#[inline]
fn set_run_below(word: u64, bit: usize) -> usize {
    (!(word << (63 - bit))).leading_zeros() as usize
}

pub fn pack_charts(
    mesh: &PreparedMesh,
    charts: Vec<ParameterizedChart>,
    config: &UnwrapConfig,
) -> (UvOutput, f64, usize) {
    if charts.is_empty() {
        return (
            UvOutput {
                positions: mesh.original_positions.clone(),
                uvs: vec![[0.0, 0.0]],
                face_positions: mesh.original_faces.clone(),
                face_uvs: vec![[0, 0, 0]; mesh.original_faces.len()],
            },
            0.0,
            1,
        );
    }

    let mut base_rotations = Vec::with_capacity(charts.len());
    let mut axis_aligned_flags = Vec::with_capacity(charts.len());
    let mut obb_extents = Vec::with_capacity(charts.len());
    for chart in &charts {
        let (angle, box_w, box_h) = min_area_box_stats(&chart.uvs);
        let area = chart.area_3d.max(1e-8);
        let bbox_area = (box_w * box_h).max(1e-12);
        let bbox_fill = (area / bbox_area).clamp(0.0, 1.0);
        let min_side = box_w.min(box_h);
        let max_side = box_w.max(box_h);
        let aspect = if min_side > 1e-8 { max_side / min_side } else { 1.0 };

        let hs_quad_loops = !config.organic_mode
            && config.use_quad_loops
            && config.axis_align_rects
            && !chart.lock_orientation;
        let dom = if hs_quad_loops && !chart.axis_aligned {
            dominant_boundary_edge_angle(chart)
        } else {
            None
        };

        let is_axis_aligned = if hs_quad_loops {
            chart.axis_aligned
                || (bbox_fill >= 0.65 && aspect >= 1.4)
                || (aspect >= 2.2 && bbox_fill >= 0.45)
                || dom.is_some_and(|(_, frac)| frac >= 0.52)
        } else {
            !chart.lock_orientation
                && config.axis_align_rects
                && (chart.axis_aligned
                    || (bbox_fill >= 0.78 && aspect >= 1.5)
                    || (aspect >= 3.0 && bbox_fill >= 0.50))
        };
        let base_angle = if chart.lock_orientation || (config.axis_align_rects && chart.axis_aligned) {
            0.0
        } else if let Some((dom_angle, _)) = dom.filter(|&(_, frac)| frac >= 0.52) {
            dom_angle
        } else {
            angle
        };
        base_rotations.push(base_angle);
        axis_aligned_flags.push(is_axis_aligned);
        obb_extents.push((min_side, max_side));
    }

    let leader_of = if config.stack_repeats && charts.len() > 1 {
        detect_repeat_leaders(mesh, &charts, &obb_extents)
    } else {
        vec![None; charts.len()]
    };

    let mut total_area_2d = 0.0f64;
    let mut order: Vec<usize> = Vec::with_capacity(charts.len());
    for (idx, chart) in charts.iter().enumerate() {
        if leader_of[idx].is_none() {
            order.push(idx);
            total_area_2d += chart.area_3d.max(1e-8);
        }
    }
    order.sort_by(|&left_index, &right_index| {
        charts[right_index]
            .area_3d
            .partial_cmp(&charts[left_index].area_3d)
            .unwrap_or(Ordering::Equal)
    });

    // The packer grid is fixed at 1024x1024 cells per tile. Scale `margin_px` from the chosen
    // `resolution` (up to 8192) into board cells; allow zero margin or up to 16 half-margin cells.
    let half_margin = if config.margin_px == 0 {
        0
    } else {
        let margin_cells = config
            .margin_px
            .saturating_mul(GRID_SIZE)
            .div_ceil(config.resolution.max(1));
        margin_cells.div_ceil(2).clamp(1, 16)
    };

    let tile_count = config.udim_tiles.clamp(1, 100);
    let theoretical_max_scale = (0.95 * tile_count as f64 / total_area_2d.max(1e-12)).sqrt();
    let initial_probe = 0.78 * theoretical_max_scale;
    let fast_mode = config.fast_mode;
    let mut boards: Vec<BoardState> = (0..tile_count).map(|_| BoardState::new()).collect();
    let mut rotated_scratch = Vec::new();
    let mut dilation_scratch = Vec::new();

    let mut low = initial_probe;
    let mut high = theoretical_max_scale;
    let mut best_scale = 0.02 * theoretical_max_scale;
    let mut best_placements: Vec<PlacedChart> = Vec::new();

    if let Some(placements) = try_pack_at_scale(
        &charts,
        &base_rotations,
        &axis_aligned_flags,
        &order,
        initial_probe,
        half_margin,
        fast_mode,
        &mut boards,
        &mut rotated_scratch,
        &mut dilation_scratch,
    ) {
        best_scale = initial_probe;
        best_placements = placements;
    } else {
        high = initial_probe;
        low = initial_probe * 0.75;
        for _shrink in 0..10 {
            if let Some(placements) = try_pack_at_scale(
                &charts,
                &base_rotations,
                &axis_aligned_flags,
                &order,
                low,
                half_margin,
                fast_mode,
                &mut boards,
                &mut rotated_scratch,
                &mut dilation_scratch,
            ) {
                best_scale = low;
                best_placements = placements;
                break;
            }
            high = low;
            low *= 0.65;
        }
    }

    let binary_steps = if fast_mode { 5 } else { 7 };
    for _step in 0..binary_steps {
        let mid = 0.5 * (low + high);
        if let Some(placements) = try_pack_at_scale(
            &charts,
            &base_rotations,
            &axis_aligned_flags,
            &order,
            mid,
            half_margin,
            fast_mode,
            &mut boards,
            &mut rotated_scratch,
            &mut dilation_scratch,
        ) {
            best_scale = mid;
            best_placements = placements;
            low = mid;
        } else {
            high = mid;
        }
    }

    // No scale fits when there are more charts than the board has room for, or when a chart has
    // no area to size it by. Fall back to one grid cell per chart so the result is still valid.
    if best_placements.len() != order.len() {
        let (grid_scale, grid_placements) =
            grid_fallback_placements(&charts, &base_rotations, &order, &mut rotated_scratch);
        best_scale = grid_scale;
        best_placements = grid_placements;
    }

    let mut placement_by_chart: Vec<Option<PlacedChart>> = vec![None; charts.len()];
    let mut tile_used = vec![false; tile_count];
    for placed in best_placements {
        let ci = placed.chart_index;
        if placed.tile_index < tile_used.len() {
            tile_used[placed.tile_index] = true;
        }
        placement_by_chart[ci] = Some(placed);
    }

    // Align congruent repeat charts directly onto their leader's exact packed placement.
    if config.stack_repeats {
        let mut leader_pts_scratch = Vec::new();
        for (dup_idx, leader_opt) in leader_of.iter().enumerate() {
            let Some(leader_idx) = *leader_opt else {
                continue;
            };
            let Some(leader_placed) = placement_by_chart[leader_idx].clone() else {
                continue;
            };
            let aligned = align_repeat_to_leader(
                &charts[dup_idx],
                &charts[leader_idx],
                &leader_placed,
                base_rotations[dup_idx],
                best_scale,
                &mut rotated_scratch,
                &mut leader_pts_scratch,
            );
            placement_by_chart[dup_idx] = Some(PlacedChart {
                chart_index: dup_idx,
                tile_index: leader_placed.tile_index,
                rotation_rad: aligned.0,
                min_x: aligned.1,
                min_y: aligned.2,
                offset_u: leader_placed.offset_u,
                offset_v: leader_placed.offset_v,
            });
        }
    }

    let udim_tiles_used = tile_used.iter().filter(|&&used| used).count().max(1);

    let mut out_uvs: Vec<[f64; 2]> = Vec::new();
    let mut out_face_uvs: Vec<[usize; 3]> = vec![[0, 0, 0]; mesh.original_faces.len()];
    let edge_pad = if tile_count > 1 {
        (half_margin as f64 / GRID_SIZE as f64).max(1e-4).min(0.05)
    } else {
        0.0
    };

    for (chart_index, chart) in charts.iter().enumerate() {
        let Some(ref placed) = placement_by_chart[chart_index] else {
            continue;
        };
        let uv_offset = out_uvs.len();
        let cos_a = placed.rotation_rad.cos();
        let sin_a = placed.rotation_rad.sin();
        let tile_u = if tile_count > 1 {
            (placed.tile_index % 10) as f64
        } else {
            0.0
        };
        let tile_v = if tile_count > 1 {
            (placed.tile_index / 10) as f64
        } else {
            0.0
        };

        for &uv_point in &chart.uvs {
            let rot_x = (uv_point[0] * cos_a - uv_point[1] * sin_a) * best_scale;
            let rot_y = (uv_point[0] * sin_a + uv_point[1] * cos_a) * best_scale;
            let local_u = (rot_x - placed.min_x + placed.offset_u).clamp(edge_pad, 1.0 - edge_pad);
            let local_v = (rot_y - placed.min_y + placed.offset_v).clamp(edge_pad, 1.0 - edge_pad);
            out_uvs.push([tile_u + local_u, tile_v + local_v]);
        }

        for (&global_face, local_face) in chart
            .disk
            .global_faces
            .iter()
            .zip(chart.disk.local_faces.iter())
        {
            out_face_uvs[global_face] = [
                uv_offset + local_face[0],
                uv_offset + local_face[1],
                uv_offset + local_face[2],
            ];
        }
    }

    let total_packed_area = total_area_2d * best_scale * best_scale;
    (
        UvOutput {
            positions: mesh.original_positions.clone(),
            uvs: out_uvs,
            face_positions: mesh.original_faces.clone(),
            face_uvs: out_face_uvs,
        },
        total_packed_area / udim_tiles_used as f64,
        udim_tiles_used,
    )
}

/// Lays charts out one per cell of a square grid, all at one shared scale.
///
/// Used only when the search finds no scale that fits. It wastes space but never overlaps and
/// never fails, which matters more for inputs like tens of thousands of loose triangles.
/// The gap between cells is a fixed share of the cell, so `margin_px` is not honored here.
fn grid_fallback_placements(
    charts: &[ParameterizedChart],
    base_rotations: &[f64],
    order: &[usize],
    rotated_scratch: &mut Vec<[f64; 2]>,
) -> (f64, Vec<PlacedChart>) {
    let columns = (order.len() as f64).sqrt().ceil().max(1.0) as usize;
    let cell_size = 1.0 / columns as f64;
    let cell_padding = 0.1 * cell_size;

    let mut largest_extent = 0.0f64;
    for &chart_index in order {
        let chart = &charts[chart_index];
        let rotation = base_rotations[chart_index];
        let (min_x, min_y, max_x, max_y) =
            rotate_and_scale_uvs_into(&chart.uvs, rotation, 1.0, rotated_scratch);
        let extent = (max_x - min_x).max(max_y - min_y);
        if extent.is_finite() {
            largest_extent = largest_extent.max(extent);
        }
    }
    let scale = if largest_extent > 1e-12 {
        (cell_size - 2.0 * cell_padding) / largest_extent
    } else {
        1.0
    };

    let mut placements = Vec::with_capacity(order.len());
    for (slot_idx, &chart_index) in order.iter().enumerate() {
        let chart = &charts[chart_index];
        let rotation = base_rotations[chart_index];
        let (min_x, min_y, _, _) =
            rotate_and_scale_uvs_into(&chart.uvs, rotation, scale, rotated_scratch);
        let column = slot_idx % columns;
        let row = slot_idx / columns;
        placements.push(PlacedChart {
            chart_index,
            tile_index: 0,
            rotation_rad: rotation,
            min_x: if min_x.is_finite() { min_x } else { 0.0 },
            min_y: if min_y.is_finite() { min_y } else { 0.0 },
            offset_u: column as f64 * cell_size + cell_padding,
            offset_v: row as f64 * cell_size + cell_padding,
        });
    }
    (scale, placements)
}

#[derive(Clone, Copy)]
struct RepeatSignature {
    tri_count: usize,
    poly_count: usize,
    area_3d: f64,
    perimeter_3d: f64,
    bbox_extents: [f64; 3],
    obb_min: f64,
    obb_max: f64,
}

fn detect_repeat_leaders(
    mesh: &PreparedMesh,
    charts: &[ParameterizedChart],
    obb_extents: &[(f64, f64)],
) -> Vec<Option<usize>> {
    let mut sigs: Vec<Option<RepeatSignature>> = Vec::with_capacity(charts.len());
    let mut poly_seen: HashSet<u32> = HashSet::default();

    for (idx, chart) in charts.iter().enumerate() {
        let tri_count = chart.disk.local_faces.len();
        if tri_count < 4 || chart.area_3d <= 1e-12 || chart.disk.boundary_loop.len() < 3 {
            sigs.push(None);
            continue;
        }
        poly_seen.clear();
        for &gf in &chart.disk.global_faces {
            poly_seen.insert(mesh.face_groups[gf]);
        }
        let poly_count = poly_seen.len();

        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &chart.disk.local_positions {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
        let mut ext = [
            (hi[0] - lo[0]).max(0.0),
            (hi[1] - lo[1]).max(0.0),
            (hi[2] - lo[2]).max(0.0),
        ];
        ext.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

        let mut perim = 0.0f64;
        let bnd = &chart.disk.boundary_loop;
        for k in 0..bnd.len() {
            let va = bnd[k];
            let vb = bnd[(k + 1) % bnd.len()];
            perim += norm_sq3(sub3(
                chart.disk.local_positions[vb],
                chart.disk.local_positions[va],
            ))
            .sqrt();
        }

        sigs.push(Some(RepeatSignature {
            tri_count,
            poly_count,
            area_3d: chart.area_3d,
            perimeter_3d: perim,
            bbox_extents: ext,
            obb_min: obb_extents[idx].0,
            obb_max: obb_extents[idx].1,
        }));
    }

    let close_rel = |a: f64, b: f64, rel_tol: f64| -> bool {
        let denom = a.abs().max(b.abs()).max(1e-8);
        (a - b).abs() / denom <= rel_tol
    };

    let mut leader_of = vec![None; charts.len()];
    let mut leaders: Vec<(usize, RepeatSignature)> = Vec::new();
    for (idx, sig_opt) in sigs.into_iter().enumerate() {
        let Some(sig) = sig_opt else {
            continue;
        };
        let matched = leaders.iter().find(|&&(_, lsig)| {
            lsig.tri_count == sig.tri_count
                && lsig.poly_count == sig.poly_count
                && close_rel(lsig.area_3d, sig.area_3d, 0.015)
                && close_rel(lsig.perimeter_3d, sig.perimeter_3d, 0.020)
                && close_rel(lsig.bbox_extents[0], sig.bbox_extents[0], 0.025)
                && close_rel(lsig.bbox_extents[1], sig.bbox_extents[1], 0.025)
                && close_rel(lsig.bbox_extents[2], sig.bbox_extents[2], 0.025)
                && close_rel(lsig.obb_min, sig.obb_min, 0.030)
                && close_rel(lsig.obb_max, sig.obb_max, 0.030)
        });
        if let Some(&(leader_idx, _)) = matched {
            leader_of[idx] = Some(leader_idx);
        } else {
            leaders.push((idx, sig));
        }
    }
    leader_of
}

fn align_repeat_to_leader(
    dup: &ParameterizedChart,
    leader: &ParameterizedChart,
    leader_placed: &PlacedChart,
    dup_base_angle: f64,
    scale: f64,
    dup_scratch: &mut Vec<[f64; 2]>,
    leader_scratch: &mut Vec<[f64; 2]>,
) -> (f64, f64, f64) {
    let (lmin_x, lmin_y, lmax_x, lmax_y) =
        rotate_and_scale_uvs_into(&leader.uvs, leader_placed.rotation_rad, scale, leader_scratch);
    let lw = (lmax_x - lmin_x).max(1e-8);
    let lh = (lmax_y - lmin_y).max(1e-8);
    for p in leader_scratch.iter_mut() {
        p[0] -= lmin_x;
        p[1] -= lmin_y;
    }

    let step = (leader_scratch.len() / 64).max(1);
    let mut best: Option<(f64, f64, f64, f64)> = None;

    for &delta in &ANGLES_4 {
        let rot = dup_base_angle + delta;
        let (dmin_x, dmin_y, dmax_x, dmax_y) =
            rotate_and_scale_uvs_into(&dup.uvs, rot, scale, dup_scratch);
        let dw = (dmax_x - dmin_x).max(1e-8);
        let dh = (dmax_y - dmin_y).max(1e-8);
        let dim_err = ((dw - lw).abs() / lw.max(dw)) + ((dh - lh).abs() / lh.max(dh));

        let mut nn_err = 0.0f64;
        let mut samples = 0usize;
        for pt in dup_scratch.iter().step_by(step) {
            let x = pt[0] - dmin_x;
            let y = pt[1] - dmin_y;
            let mut min_d2 = f64::INFINITY;
            for lpt in leader_scratch.iter().step_by(step) {
                let d2 = (x - lpt[0]).powi(2) + (y - lpt[1]).powi(2);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            nn_err += min_d2;
            samples += 1;
        }
        let score = dim_err * 0.25 + nn_err / samples.max(1) as f64;
        if best.is_none_or(|b| score < b.0) {
            best = Some((score, rot, dmin_x, dmin_y));
        }
    }

    let (_, rot, min_x, min_y) = best.unwrap_or((0.0, dup_base_angle, 0.0, 0.0));
    (rot, min_x, min_y)
}

const ANGLES_8: [f64; 8] = [
    0.0,
    std::f64::consts::FRAC_PI_4,
    std::f64::consts::FRAC_PI_2,
    3.0 * std::f64::consts::FRAC_PI_4,
    std::f64::consts::PI,
    5.0 * std::f64::consts::FRAC_PI_4,
    3.0 * std::f64::consts::FRAC_PI_2,
    7.0 * std::f64::consts::FRAC_PI_4,
];
const ANGLES_4: [f64; 4] = [
    0.0,
    std::f64::consts::FRAC_PI_2,
    std::f64::consts::PI,
    3.0 * std::f64::consts::FRAC_PI_2,
];
const ANGLES_2: [f64; 2] = [0.0, std::f64::consts::FRAC_PI_2];
const ANGLES_LOCKED: [f64; 1] = [0.0];

fn try_pack_at_scale(
    charts: &[ParameterizedChart],
    base_rotations: &[f64],
    axis_aligned_flags: &[bool],
    order: &[usize],
    scale: f64,
    half_margin: usize,
    fast_mode: bool,
    boards: &mut [BoardState],
    rotated_scratch: &mut Vec<[f64; 2]>,
    dilation_scratch: &mut Vec<u64>,
) -> Option<Vec<PlacedChart>> {
    for board in boards.iter_mut() {
        board.reset();
    }
    let mut placements = Vec::with_capacity(order.len());

    for (rank, &chart_index) in order.iter().enumerate() {
        let chart = &charts[chart_index];
        let base_angle = base_rotations[chart_index];
        let is_axis_aligned = axis_aligned_flags[chart_index];
        let (angle_offsets, first_fit_only): (&[f64], bool) = if chart.lock_orientation {
            (&ANGLES_LOCKED, fast_mode || rank >= 36)
        } else if fast_mode {
            if rank < 8 {
                (&ANGLES_4, false)
            } else {
                (&ANGLES_2, true)
            }
        } else if is_axis_aligned {
            if rank < 36 {
                (&ANGLES_4, false)
            } else {
                (&ANGLES_2, true)
            }
        } else if rank < 12 {
            (&ANGLES_8, false)
        } else if rank < 36 {
            (&ANGLES_4, false)
        } else {
            (&ANGLES_2, true)
        };

        let mut best_choice: Option<(usize, usize, usize, usize, f64, f64, f64, RasterMask)> =
            None;

        'angle_loop: for &delta_angle in angle_offsets {
            let rotation = base_angle + delta_angle;
            let (min_x, min_y, max_x, max_y) =
                rotate_and_scale_uvs_into(&chart.uvs, rotation, scale, rotated_scratch);
            let width_cells = ((max_x - min_x) * GRID_SIZE as f64).ceil() as usize + 1;
            let height_cells = ((max_y - min_y) * GRID_SIZE as f64).ceil() as usize + 1;

            if width_cells + 2 * half_margin > GRID_SIZE || height_cells + 2 * half_margin > GRID_SIZE {
                continue;
            }

            let mask = rasterize_island_bitset(
                rotated_scratch,
                &chart.disk.local_faces,
                min_x,
                min_y,
                width_cells,
                height_cells,
                half_margin,
                dilation_scratch,
            );

            for (tile_idx, board) in boards.iter().enumerate() {
                if let Some((gx, gy, cost)) = find_fit(board, &mask, first_fit_only, fast_mode) {
                    if best_choice.as_ref().is_none_or(|best| cost < best.3) {
                        best_choice =
                            Some((tile_idx, gx, gy, cost, rotation, min_x, min_y, mask.clone()));
                        if first_fit_only {
                            break 'angle_loop;
                        }
                    }
                    // For earlier tiles, still check if a clean fit happened on an empty/earlier tile?
                    // Breaking after finding a fit on tile 0.. avoids scattering small islands unnecessarily
                    // unless first_fit_only is false? Actually if a tile already has room at low cost,
                    // checking other tiles gives better tight fill when `first_fit_only == false`, OR
                    // we add a tiny tile penalty `(tile_idx * 8)` so tiles fill sequentially 1001, 1002...
                }
            }
        }

        let (tile_idx, gx, gy, _, rotation, min_x, min_y, mask) = best_choice?;
        let board = &mut boards[tile_idx];
        let bucket = size_bucket(mask.width_cells.max(mask.height_cells));
        board.stamp(&mask, gx, gy);
        if bucket < board.size_cursors.len() {
            board.size_cursors[bucket] = gy.saturating_sub(4);
        }

        placements.push(PlacedChart {
            chart_index,
            tile_index: tile_idx,
            rotation_rad: rotation,
            min_x,
            min_y,
            offset_u: (gx + half_margin) as f64 / GRID_SIZE as f64,
            offset_v: (gy + half_margin) as f64 / GRID_SIZE as f64,
        });
    }

    Some(placements)
}

#[inline]
fn size_bucket(max_dim: usize) -> usize {
    if max_dim <= 8 {
        0
    } else if max_dim <= 16 {
        1
    } else if max_dim <= 32 {
        2
    } else if max_dim <= 64 {
        3
    } else {
        4
    }
}

fn find_fit(
    board: &BoardState,
    mask: &RasterMask,
    first_fit_only: bool,
    fast_mode: bool,
) -> Option<(usize, usize, usize)> {
    let max_x = GRID_SIZE.saturating_sub(mask.width_cells);
    let max_y = GRID_SIZE.saturating_sub(mask.height_cells);
    let max_dim = mask.width_cells.max(mask.height_cells);

    let step = if fast_mode {
        if max_dim > 96 {
            4
        } else if max_dim > 16 {
            2
        } else {
            1
        }
    } else if max_dim > 128 {
        4
    } else if max_dim > 32 {
        2
    } else {
        1
    };

    let bucket = size_bucket(max_dim);
    let start_y = if first_fit_only {
        board.size_cursors[bucket].min(max_y)
    } else {
        0
    };

    if first_fit_only {
        for range in [start_y..=max_y, 0..=start_y.saturating_sub(1)] {
            let mut gy = *range.start();
            let end_y = *range.end();
            while gy <= end_y {
                if board.row_full[gy] {
                    gy += step;
                    continue;
                }
                let probe_row_offset = (gy + mask.probe_y) * WORDS_PER_ROW;
                let mut gx = 0usize;
                while gx <= max_x {
                    let board_x = gx + mask.probe_x;
                    let board_word = board.rows[probe_row_offset + (board_x >> 6)];
                    let shifted = board_word >> (board_x & 63);
                    if (shifted & 1) != 0 {
                        let ones_run = (!shifted).trailing_zeros() as usize;
                        let advance = if step == 1 {
                            ones_run
                        } else {
                            ones_run.div_ceil(step) * step
                        };
                        gx += advance;
                        continue;
                    }
                    let blocked = board.blocked_advance(mask, gx, gy);
                    if blocked == 0 {
                        let score = (gx + mask.width_cells).max(gy + mask.height_cells) * 4 + gy + gx;
                        return Some((gx, gy, score));
                    }
                    gx += blocked.div_ceil(step) * step;
                }
                gy += step;
            }
        }
        return None;
    }

    let mut best: Option<(usize, usize, usize)> = None;
    let mut gy = 0usize;
    while gy <= max_y {
        let min_row_score = (gy + mask.height_cells) * 4 + gy;
        if best.is_some_and(|best_hit| min_row_score >= best_hit.2) {
            break;
        }
        if board.row_full[gy] {
            gy += step;
            continue;
        }
        let probe_row_offset = (gy + mask.probe_y) * WORDS_PER_ROW;
        let mut gx = 0usize;
        while gx <= max_x {
            let score = (gx + mask.width_cells).max(gy + mask.height_cells) * 4 + gy + gx;
            if best.is_some_and(|best_hit| score >= best_hit.2) {
                break;
            }
            let board_x = gx + mask.probe_x;
            let board_word = board.rows[probe_row_offset + (board_x >> 6)];
            let shifted = board_word >> (board_x & 63);
            if (shifted & 1) != 0 {
                let ones_run = (!shifted).trailing_zeros() as usize;
                let advance = if step == 1 {
                    ones_run
                } else {
                    ones_run.div_ceil(step) * step
                };
                gx += advance;
                continue;
            }
            let blocked = board.blocked_advance(mask, gx, gy);
            if blocked == 0 {
                best = Some((gx, gy, score));
                break;
            }
            gx += blocked.div_ceil(step) * step;
        }
        gy += step;
    }

    // Local +-3px polish for large islands placed with coarse stride.
    if let Some((bx, by, mut best_score)) = best {
        if step > 1 {
            let mut best_xy = (bx, by);
            let y_low = by.saturating_sub(3);
            let y_high = (by + 3).min(max_y);
            let x_low = bx.saturating_sub(3);
            let x_high = (bx + 3).min(max_x);
            for gy_fine in y_low..=y_high {
                for gx_fine in x_low..=x_high {
                    let score =
                        (gx_fine + mask.width_cells).max(gy_fine + mask.height_cells) * 4 + gy_fine + gx_fine;
                    if score < best_score && board.fits(mask, gx_fine, gy_fine) {
                        best_score = score;
                        best_xy = (gx_fine, gy_fine);
                    }
                }
            }
            return Some((best_xy.0, best_xy.1, best_score));
        }
    }

    best
}

fn rotate_and_scale_uvs_into(
    uvs: &[[f64; 2]],
    angle: f64,
    scale: f64,
    out: &mut Vec<[f64; 2]>,
) -> (f64, f64, f64, f64) {
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    out.clear();
    out.reserve(uvs.len());

    for &uv_point in uvs {
        let rot_x = (uv_point[0] * cos_a - uv_point[1] * sin_a) * scale;
        let rot_y = (uv_point[0] * sin_a + uv_point[1] * cos_a) * scale;
        min_x = min_x.min(rot_x);
        min_y = min_y.min(rot_y);
        max_x = max_x.max(rot_x);
        max_y = max_y.max(rot_y);
        out.push([rot_x, rot_y]);
    }
    (min_x, min_y, max_x, max_y)
}

/// How far outside a triangle (in barycentric units) a cell centre may sit and still count as
/// covered. Keeps the mask conservative so neighbouring islands never share a texel.
const COVERAGE_SLACK: f64 = 0.02 + 1e-9;

/// Sets cells `first_cell..=last_cell` in a row of 64-bit words.
#[inline]
fn fill_row_span(row_words: &mut [u64], first_cell: usize, last_cell: usize) {
    let first_word = first_cell >> 6;
    let last_word = last_cell >> 6;
    let low_mask = u64::MAX << (first_cell & 63);
    let high_mask = u64::MAX >> (63 - (last_cell & 63));
    if first_word == last_word {
        row_words[first_word] |= low_mask & high_mask;
        return;
    }
    row_words[first_word] |= low_mask;
    for word in &mut row_words[first_word + 1..last_word] {
        *word = u64::MAX;
    }
    row_words[last_word] |= high_mask;
}

fn rasterize_island_bitset(
    rotated_uvs: &[[f64; 2]],
    faces: &[[usize; 3]],
    min_x: f64,
    min_y: f64,
    inner_w: usize,
    inner_h: usize,
    half_margin: usize,
    dilation_scratch: &mut Vec<u64>,
) -> RasterMask {
    let width_cells = inner_w + 2 * half_margin;
    let height_cells = inner_h + 2 * half_margin;
    let word_stride = width_cells.div_ceil(64);
    let total_words = height_cells * word_stride;
    let mut words = vec![0u64; total_words];
    let pad = half_margin as f64;
    let scale = GRID_SIZE as f64;

    for face in faces {
        let p0 = [
            (rotated_uvs[face[0]][0] - min_x) * scale + pad,
            (rotated_uvs[face[0]][1] - min_y) * scale + pad,
        ];
        let p1 = [
            (rotated_uvs[face[1]][0] - min_x) * scale + pad,
            (rotated_uvs[face[1]][1] - min_y) * scale + pad,
        ];
        let p2 = [
            (rotated_uvs[face[2]][0] - min_x) * scale + pad,
            (rotated_uvs[face[2]][1] - min_y) * scale + pad,
        ];

        for point in [p0, p1, p2] {
            let vert_x = (point[0].floor().max(0.0) as usize).min(width_cells - 1);
            let vert_y = (point[1].floor().max(0.0) as usize).min(height_cells - 1);
            words[vert_y * word_stride + (vert_x >> 6)] |= 1u64 << (vert_x & 63);
        }

        let bx0 = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let bx1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as usize + 1).min(width_cells - 1);
        let by0 = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let by1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as usize + 1).min(height_cells - 1);

        let area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area2.abs() <= 1e-10 {
            continue;
        }
        let inv_a2 = 1.0 / area2;
        let dw0_dx = (p1[1] - p2[1]) * inv_a2;
        let dw1_dx = (p2[1] - p0[1]) * inv_a2;
        let dw0_dy = (p2[0] - p1[0]) * inv_a2;
        let dw1_dy = (p0[0] - p2[0]) * inv_a2;

        let x_start_center = bx0 as f64 + 0.5;
        let y_start_center = by0 as f64 + 0.5;
        let mut row_w0 =
            ((p1[0] - x_start_center) * (p2[1] - y_start_center) - (p2[0] - x_start_center) * (p1[1] - y_start_center)) * inv_a2;
        let mut row_w1 =
            ((p2[0] - x_start_center) * (p0[1] - y_start_center) - (p0[0] - x_start_center) * (p2[1] - y_start_center)) * inv_a2;

        // Each barycentric weight is linear along a row, so the cells that pass the coverage test
        // form one span. Solve for its ends instead of testing every cell of the bounding box.
        let last_step = (bx1 - bx0) as f64;
        let dw2_dx = -(dw0_dx + dw1_dx);
        for cell_y in by0..=by1 {
            let row_w2 = 1.0 - row_w0 - row_w1;
            let mut span_low = 0.0f64;
            let mut span_high = last_step;
            for (row_weight, weight_step) in [(row_w0, dw0_dx), (row_w1, dw1_dx), (row_w2, dw2_dx)] {
                let slack = row_weight + COVERAGE_SLACK;
                if weight_step > 0.0 {
                    span_low = span_low.max(-slack / weight_step);
                } else if weight_step < 0.0 {
                    span_high = span_high.min(-slack / weight_step);
                } else if slack < 0.0 {
                    span_high = -1.0;
                }
            }
            if span_low <= span_high {
                let first_cell = bx0 + span_low.ceil() as usize;
                let last_cell = bx0 + span_high.floor() as usize;
                if first_cell <= last_cell {
                    fill_row_span(&mut words[cell_y * word_stride..], first_cell, last_cell);
                }
            }
            row_w0 += dw0_dy;
            row_w1 += dw1_dy;
        }
    }

    // Exact 64-bit bitwise Chebyshev dilation of radius `half_margin`: horizontal then vertical passes.
    let rem_bits = width_cells & 63;
    let last_word_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1u64 << rem_bits) - 1
    };

    for _step in 0..half_margin {
        for row in 0..height_cells {
            let row_off = row * word_stride;
            let mut prev_carry = 0u64;
            for word_col in 0..word_stride {
                let current_word = words[row_off + word_col];
                let next_borrow = if word_col + 1 < word_stride {
                    (words[row_off + word_col + 1] & 1) << 63
                } else {
                    0
                };
                let dilated = current_word
                    | (current_word << 1)
                    | (current_word >> 1)
                    | prev_carry
                    | next_borrow;
                prev_carry = current_word >> 63;
                words[row_off + word_col] = if word_col + 1 == word_stride {
                    dilated & last_word_mask
                } else {
                    dilated
                };
            }
        }
    }

    dilation_scratch.resize(total_words, 0u64);
    for _step in 0..half_margin {
        dilation_scratch[..total_words].copy_from_slice(&words);
        for row in 0..height_cells {
            let row_off = row * word_stride;
            for word_col in 0..word_stride {
                let mut combined = dilation_scratch[row_off + word_col];
                if row > 0 {
                    combined |= dilation_scratch[(row - 1) * word_stride + word_col];
                }
                if row + 1 < height_cells {
                    combined |= dilation_scratch[(row + 1) * word_stride + word_col];
                }
                words[row_off + word_col] = combined;
            }
        }
    }

    let mut row_counts = Vec::with_capacity(height_cells);
    let mut probe_x = 0usize;
    let mut probe_y = 0usize;
    let mut best_row_pop = 0u32;

    for row in 0..height_cells {
        let row_off = row * word_stride;
        let mut row_pop = 0u32;
        for word_col in 0..word_stride {
            row_pop += words[row_off + word_col].count_ones();
        }
        if row_pop > best_row_pop {
            best_row_pop = row_pop;
            probe_y = row;
            for word_col in 0..word_stride {
                let word = words[row_off + word_col];
                if word != 0 {
                    probe_x = word_col * 64 + word.trailing_zeros() as usize;
                    break;
                }
            }
        }
        if row_pop > 0 {
            row_counts.push((row, row_pop));
        }
    }

    row_counts.sort_unstable_by(|left, right| right.1.cmp(&left.1));
    let mut non_zero_words = Vec::with_capacity(row_counts.len() * word_stride);
    for (row, _) in row_counts {
        let row_off = row * word_stride;
        for word_col in 0..word_stride {
            let word = words[row_off + word_col];
            if word != 0 {
                non_zero_words.push((row, word_col, word));
            }
        }
    }

    RasterMask {
        width_cells,
        height_cells,
        words,
        word_stride,
        non_zero_words,
        probe_x,
        probe_y,
    }
}

fn dominant_boundary_edge_angle(chart: &ParameterizedChart) -> Option<(f64, f64)> {
    let bnd = &chart.disk.boundary_loop;
    if bnd.len() < 3 {
        return None;
    }
    const BINS: usize = 180;
    const QUARTER_TURN: f64 = std::f64::consts::FRAC_PI_2;
    let mut hist = [0.0f64; BINS];
    let mut edges_info: Vec<(f64, f64)> = Vec::with_capacity(bnd.len());
    let mut total_bnd_len = 0.0f64;

    for k in 0..bnd.len() {
        let p0 = chart.uvs[bnd[k]];
        let p1 = chart.uvs[bnd[(k + 1) % bnd.len()]];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len <= 1e-9 || !len.is_finite() {
            continue;
        }
        let theta = dy.atan2(dx).rem_euclid(QUARTER_TURN);
        let bin = ((theta / QUARTER_TURN) * BINS as f64).floor() as usize % BINS;
        hist[bin] += len;
        total_bnd_len += len;
        edges_info.push((theta, len));
    }
    if total_bnd_len <= 1e-9 || edges_info.is_empty() {
        return None;
    }

    let mut best_bin = 0usize;
    let mut peak_len = -1.0f64;
    for b in 0..BINS {
        let mut window = 0.0f64;
        for d in -2isize..=2isize {
            let idx = (b + BINS).wrapping_add_signed(d) % BINS;
            window += hist[idx];
        }
        if window > peak_len {
            peak_len = window;
            best_bin = b;
        }
    }

    let bin_center = (best_bin as f64 + 0.5) * (QUARTER_TURN / BINS as f64);
    let tol_rad = 2.5f64.to_radians();
    let mut sum_cos = 0.0f64;
    let mut sum_sin = 0.0f64;
    for &(theta, len) in &edges_info {
        let mut diff = (theta - bin_center).rem_euclid(QUARTER_TURN);
        if diff > 0.5 * QUARTER_TURN {
            diff -= QUARTER_TURN;
        }
        if diff.abs() <= tol_rad {
            let a4 = 4.0 * theta;
            sum_cos += len * a4.cos();
            sum_sin += len * a4.sin();
        }
    }
    if sum_cos * sum_cos + sum_sin * sum_sin <= 1e-20 {
        return None;
    }
    let avg_theta = sum_sin.atan2(sum_cos).rem_euclid(std::f64::consts::TAU) * 0.25;
    let frac = (peak_len / total_bnd_len).clamp(0.0, 1.0);
    Some((-avg_theta, frac))
}

pub fn min_area_box_stats(uvs: &[[f64; 2]]) -> (f64, f64, f64) {
    if uvs.len() < 3 {
        return (0.0, 0.0, 0.0);
    }
    let hull = convex_hull_2d(uvs);
    if hull.len() < 3 {
        return (0.0, 0.0, 0.0);
    }
    let mut best_angle = 0.0f64;
    let mut best_area = f64::INFINITY;
    let mut best_w = 0.0f64;
    let mut best_h = 0.0f64;

    for vertex_index in 0..hull.len() {
        let point_a = hull[vertex_index];
        let point_b = hull[(vertex_index + 1) % hull.len()];
        let delta_x = point_b[0] - point_a[0];
        let delta_y = point_b[1] - point_a[1];
        if delta_x * delta_x + delta_y * delta_y <= 1e-16 {
            continue;
        }
        let angle = -delta_y.atan2(delta_x);
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &point in &hull {
            let rot_x = point[0] * cos_a - point[1] * sin_a;
            let rot_y = point[0] * sin_a + point[1] * cos_a;
            min_x = min_x.min(rot_x);
            min_y = min_y.min(rot_y);
            max_x = max_x.max(rot_x);
            max_y = max_y.max(rot_y);
        }
        let width = max_x - min_x;
        let height = max_y - min_y;
        let area = width * height;
        if area < best_area {
            best_area = area;
            best_angle = angle;
            best_w = width;
            best_h = height;
        }
    }
    (best_angle, best_w, best_h)
}

fn convex_hull_2d(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|left_point, right_point| {
        left_point[0]
            .partial_cmp(&right_point[0])
            .unwrap_or(Ordering::Equal)
            .then_with(|| left_point[1].partial_cmp(&right_point[1]).unwrap_or(Ordering::Equal))
    });
    sorted.dedup_by(|left_point, right_point| {
        (left_point[0] - right_point[0]).abs() < 1e-12
            && (left_point[1] - right_point[1]).abs() < 1e-12
    });
    if sorted.len() < 3 {
        return sorted;
    }

    let cross2 = |origin: [f64; 2], point_a: [f64; 2], point_b: [f64; 2]| -> f64 {
        (point_a[0] - origin[0]) * (point_b[1] - origin[1])
            - (point_a[1] - origin[1]) * (point_b[0] - origin[0])
    };

    let mut lower = Vec::new();
    for &point in &sorted {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], point) <= 0.0
        {
            lower.pop();
        }
        lower.push(point);
    }

    let mut upper = Vec::new();
    for &point in sorted.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], point) <= 0.0
        {
            upper.pop();
        }
        upper.push(point);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}
