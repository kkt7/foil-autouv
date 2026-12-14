use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use foil_core::{
    pack_existing_uvs, preview_seams, segment_hard_surface_parts, unwrap_and_pack, MeshInput,
    UnwrapConfig,
};

pub const FOIL_STATUS_OK: i32 = 0;
pub const FOIL_STATUS_INVALID_INPUT: i32 = 1;
pub const FOIL_STATUS_UNWRAP_ERROR: i32 = 2;
pub const FOIL_STATUS_PANIC: i32 = 3;

#[repr(C)]
pub struct FoilResult {
    pub uvs_ptr: *mut f32,
    pub uvs_len: usize,
    pub status: i32,
    pub chart_count: u32,
    pub udim_tiles_used: u32,
    pub pack_coverage: f32,
    pub runtime_ms: f32,
    pub pct_over_1_5x: f32,
    pub max_stretch: f32,
}

impl FoilResult {
    fn error(status: i32) -> Self {
        Self {
            uvs_ptr: std::ptr::null_mut(),
            uvs_len: 0,
            status,
            chart_count: 0,
            udim_tiles_used: 0,
            pack_coverage: 0.0,
            runtime_ms: 0.0,
            pct_over_1_5x: 0.0,
            max_stretch: 1.0,
        }
    }
}

#[repr(C)]
pub struct FoilSeamResult {
    pub edges_ptr: *mut u32,
    pub edges_len: usize,
    pub status: i32,
}

impl FoilSeamResult {
    fn error(status: i32) -> Self {
        Self {
            edges_ptr: std::ptr::null_mut(),
            edges_len: 0,
            status,
        }
    }
}

fn build_mesh_input(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
) -> Result<MeshInput, i32> {
    if positions_ptr.is_null() || faces_ptr.is_null() || vertex_count == 0 || face_count == 0 {
        return Err(FOIL_STATUS_INVALID_INPUT);
    }

    let pos_len = vertex_count
        .checked_mul(3)
        .ok_or(FOIL_STATUS_INVALID_INPUT)?;
    let face_len = face_count
        .checked_mul(3)
        .ok_or(FOIL_STATUS_INVALID_INPUT)?;
    let seam_len = forced_seam_count
        .checked_mul(2)
        .ok_or(FOIL_STATUS_INVALID_INPUT)?;
    let _out_uv_len = face_count
        .checked_mul(6)
        .ok_or(FOIL_STATUS_INVALID_INPUT)?;

    // SAFETY: Caller guarantees non-null pointers cover at least `pos_len` and `face_len` elements.
    let raw_positions = unsafe { slice::from_raw_parts(positions_ptr, pos_len) };
    let raw_faces = unsafe { slice::from_raw_parts(faces_ptr, face_len) };

    let mut positions = Vec::with_capacity(vertex_count);
    for chunk in raw_positions.chunks_exact(3) {
        let p = [chunk[0] as f64, chunk[1] as f64, chunk[2] as f64];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(FOIL_STATUS_INVALID_INPUT);
        }
        positions.push(p);
    }

    let mut faces = Vec::with_capacity(face_count);
    for chunk in raw_faces.chunks_exact(3) {
        let a = chunk[0] as usize;
        let b = chunk[1] as usize;
        let c = chunk[2] as usize;
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            return Err(FOIL_STATUS_INVALID_INPUT);
        }
        faces.push([a, b, c]);
    }

    let mut forced_seams = Vec::with_capacity(forced_seam_count);
    if forced_seam_count > 0 {
        if forced_seams_ptr.is_null() {
            return Err(FOIL_STATUS_INVALID_INPUT);
        }
        // SAFETY: Caller guarantees `forced_seams_ptr` is valid for `seam_len` elements when `forced_seam_count > 0`.
        let raw_seams = unsafe { slice::from_raw_parts(forced_seams_ptr, seam_len) };
        for chunk in raw_seams.chunks_exact(2) {
            let a = chunk[0] as usize;
            let b = chunk[1] as usize;
            if a >= vertex_count || b >= vertex_count {
                return Err(FOIL_STATUS_INVALID_INPUT);
            }
            forced_seams.push([a, b]);
        }
    }

    let face_groups = if face_group_count > 0 {
        if face_groups_ptr.is_null() || face_group_count != face_count {
            return Err(FOIL_STATUS_INVALID_INPUT);
        }
        // SAFETY: Caller guarantees `face_groups_ptr` is valid for `face_group_count` elements.
        unsafe { slice::from_raw_parts(face_groups_ptr, face_group_count) }.to_vec()
    } else {
        Vec::new()
    };

    Ok(MeshInput {
        positions,
        faces,
        forced_seams,
        face_groups,
    })
}

#[repr(C)]
pub struct FoilPartResult {
    pub parts_ptr: *mut u32,
    pub parts_len: usize,
    pub part_count: u32,
    pub status: i32,
}

impl FoilPartResult {
    fn error(status: i32) -> Self {
        Self {
            parts_ptr: std::ptr::null_mut(),
            parts_len: 0,
            part_count: 0,
            status,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FoilUnwrapConfig {
    pub margin_px: u32,
    pub resolution: u32,
    pub fast: bool,
    pub straighten_strips: bool,
    pub axis_align_rects: bool,
    pub straighten_tolerance: f32,
    pub symmetry_x: bool,
    pub udim_tiles: u32,
    pub min_island_faces: u32,
    pub target_islands: u32,
    pub join_islands: f32,
    pub seam_bias: u8,
    pub orient_uvs: bool,
    pub stack_repeats: bool,
    pub organic_mode: bool,
    pub use_quad_loops: bool,
    pub hard_crease_deg: f32,
    pub bevel_cap_deg: f32,
    pub visibility_weight: f32,
    pub quad_loop_turn_penalty: f32,
    pub slim_iters: u32,
    pub coaxial_tube_merge: bool,
    pub max_merge_stretch: f32,
    pub force_split_to_target: bool,
    pub split_balance: f32,
    pub split_ratio: f32,
    pub split_direction: u8,
    pub enable_hard_surface_segmentation: bool,
    pub edge_weight_pairs_ptr: *const u32,
    pub edge_weight_values_ptr: *const f32,
    pub edge_weight_count: usize,
}

impl Default for FoilUnwrapConfig {
    fn default() -> Self {
        Self {
            margin_px: 4,
            resolution: 1024,
            fast: false,
            straighten_strips: true,
            axis_align_rects: true,
            straighten_tolerance: 3.5,
            symmetry_x: false,
            udim_tiles: 1,
            min_island_faces: 6,
            target_islands: 0,
            join_islands: 0.30,
            seam_bias: 1,
            orient_uvs: false,
            stack_repeats: false,
            organic_mode: false,
            use_quad_loops: true,
            hard_crease_deg: 45.0,
            bevel_cap_deg: 60.0,
            visibility_weight: 1.0,
            quad_loop_turn_penalty: 4.5,
            slim_iters: 24,
            coaxial_tube_merge: true,
            max_merge_stretch: 3.8,
            force_split_to_target: false,
            split_balance: 0.85,
            split_ratio: 0.50,
            split_direction: 0,
            enable_hard_surface_segmentation: true,
            edge_weight_pairs_ptr: std::ptr::null(),
            edge_weight_values_ptr: std::ptr::null(),
            edge_weight_count: 0,
        }
    }
}

impl FoilUnwrapConfig {
    fn to_core_config_with_weights(self, vertex_count: usize) -> Result<UnwrapConfig, i32> {
        let mut config = UnwrapConfig::default();
        config.margin_px = self.margin_px as usize;
        if self.resolution >= 64 {
            config.resolution = self.resolution as usize;
        }
        config.fast_mode = self.fast;
        config.straighten_strips = self.straighten_strips;
        config.axis_align_rects = self.axis_align_rects;
        if self.straighten_tolerance.is_finite() {
            config.straighten_tolerance = (self.straighten_tolerance as f64).clamp(2.0, 12.0);
        }
        config.symmetry_x = self.symmetry_x;
        config.udim_tiles = self.udim_tiles.max(1) as usize;
        config.min_island_faces = self.min_island_faces as usize;
        config.target_islands = self.target_islands as usize;
        if self.join_islands.is_finite() {
            config.join_islands = (self.join_islands as f64).clamp(0.0, 1.0);
        }
        config.seam_bias = self.seam_bias.min(2);
        config.orient_uvs = self.orient_uvs;
        config.stack_repeats = self.stack_repeats;
        config.organic_mode = self.organic_mode;
        config.use_quad_loops = self.use_quad_loops;
        if self.hard_crease_deg.is_finite() {
            config.hard_crease_deg = (self.hard_crease_deg as f64).clamp(5.0, 175.0);
        }
        if self.bevel_cap_deg.is_finite() {
            config.bevel_cap_deg = (self.bevel_cap_deg as f64).clamp(15.0, 90.0);
        }
        if self.visibility_weight.is_finite() {
            config.visibility_weight = (self.visibility_weight as f64).clamp(0.0, 2.0);
        }
        if self.quad_loop_turn_penalty.is_finite() {
            config.quad_loop_turn_penalty = (self.quad_loop_turn_penalty as f64).clamp(0.0, 10.0);
        }
        if self.slim_iters >= 1 {
            config.slim_iters = (self.slim_iters as usize).clamp(1, 200);
        }
        config.coaxial_tube_merge = self.coaxial_tube_merge;
        if self.max_merge_stretch.is_finite() {
            config.max_merge_stretch = (self.max_merge_stretch as f64).clamp(1.5, 12.0);
        }
        config.force_split_to_target = self.force_split_to_target;
        if self.split_balance.is_finite() {
            config.split_balance = (self.split_balance as f64).clamp(0.0, 1.0);
        }
        if self.split_ratio.is_finite() {
            config.split_ratio = (self.split_ratio as f64).clamp(0.1, 0.9);
        }
        config.split_direction = self.split_direction.min(3);
        config.enable_hard_surface_segmentation = self.enable_hard_surface_segmentation;

        if self.edge_weight_count > 0 {
            if self.edge_weight_pairs_ptr.is_null() || self.edge_weight_values_ptr.is_null() {
                return Err(FOIL_STATUS_INVALID_INPUT);
            }
            let pair_len = self
                .edge_weight_count
                .checked_mul(2)
                .ok_or(FOIL_STATUS_INVALID_INPUT)?;
            // SAFETY: Caller guarantees pointers cover `pair_len` and `edge_weight_count` items.
            let raw_pairs = unsafe { slice::from_raw_parts(self.edge_weight_pairs_ptr, pair_len) };
            let raw_vals =
                unsafe { slice::from_raw_parts(self.edge_weight_values_ptr, self.edge_weight_count) };
            let mut weights = Vec::with_capacity(self.edge_weight_count);
            for (chunk, &val) in raw_pairs.chunks_exact(2).zip(raw_vals.iter()) {
                let va = chunk[0] as usize;
                let vb = chunk[1] as usize;
                if va >= vertex_count || vb >= vertex_count || !val.is_finite() {
                    return Err(FOIL_STATUS_INVALID_INPUT);
                }
                weights.push(([va, vb], (val as f64).clamp(-1.0, 1.0)));
            }
            config.edge_seam_weights = weights;
        }
        Ok(config)
    }
}

fn unwrap_with_core_config(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    config: &UnwrapConfig,
) -> FoilResult {
    let input = match build_mesh_input(
        positions_ptr,
        vertex_count,
        faces_ptr,
        face_count,
        forced_seams_ptr,
        forced_seam_count,
        face_groups_ptr,
        face_group_count,
    ) {
        Ok(input) => input,
        Err(status) => return FoilResult::error(status),
    };

    let (uv_output, stats) = match unwrap_and_pack(&input, config) {
        Ok(outcome) => outcome,
        Err(_) => return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR),
    };
    if std::env::var_os("FOIL_DEBUG_STATS").is_some() {
        eprintln!(
            "[foil-stages] verts={} tris={} (a)manifold={} -> (b)seg={} (bevel_caps={}) -> (c)post_slim={} (splits={} cup_slits={}) -> (d)final={} (absorbed={} rectified={} udims={}) | jagged_deg: seg={:.1}({:.1}%) -> post_slim={:.1}({:.1}%) -> final={:.1}({:.1}%) chains_fixed={} | pack_scale={:.4} (prep={:.1} vis={:.1} seg={:.1} param={:.1} pack={:.1}ms)",
            vertex_count,
            face_count,
            stats.manifold_component_count,
            stats.segment_chart_count,
            stats.bevel_caps_split,
            stats.pre_merge_chart_count,
            stats.split_count,
            stats.cup_slits_cut,
            stats.chart_count,
            stats.absorbed_chart_count,
            stats.rectified_chart_count,
            stats.udim_tiles_used,
            stats.seg_mean_turn_deg,
            stats.seg_sharp_turn_pct,
            stats.post_slim_mean_turn_deg,
            stats.post_slim_sharp_turn_pct,
            stats.final_mean_turn_deg,
            stats.final_sharp_turn_pct,
            stats.chains_straightened,
            stats.pack_scale,
            stats.prep_ms,
            stats.visibility_ms,
            stats.segment_ms,
            stats.parameterize_ms,
            stats.pack_ms
        );
    }

    if uv_output.face_uvs.len() != face_count {
        return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
    }

    let mut flat_uvs = Vec::with_capacity(face_count * 6);
    for &[i0, i1, i2] in &uv_output.face_uvs {
        let Some(&uv0) = uv_output.uvs.get(i0) else {
            return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
        };
        let Some(&uv1) = uv_output.uvs.get(i1) else {
            return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
        };
        let Some(&uv2) = uv_output.uvs.get(i2) else {
            return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
        };
        flat_uvs.push(uv0[0] as f32);
        flat_uvs.push(uv0[1] as f32);
        flat_uvs.push(uv1[0] as f32);
        flat_uvs.push(uv1[1] as f32);
        flat_uvs.push(uv2[0] as f32);
        flat_uvs.push(uv2[1] as f32);
    }

    let boxed = flat_uvs.into_boxed_slice();
    let uvs_len = boxed.len();
    let uvs_ptr = Box::into_raw(boxed) as *mut f32;

    FoilResult {
        uvs_ptr,
        uvs_len,
        status: FOIL_STATUS_OK,
        chart_count: stats.chart_count as u32,
        udim_tiles_used: stats.udim_tiles_used as u32,
        pack_coverage: stats.pack_scale as f32,
        runtime_ms: stats.runtime_ms as f32,
        pct_over_1_5x: stats.pct_over_1_5x as f32,
        max_stretch: stats.max_stretch as f32,
    }
}

/// Unwraps and packs a triangle mesh into `[0, 1]` UV space (or multi-tile UDIM space),
/// returning 6 `f32` values per input triangle plus pack & distortion telemetry.
///
/// # Safety
/// The caller must ensure `positions_ptr` (at least `vertex_count * 3` floats), `faces_ptr`
/// (at least `face_count * 3` indices), optional `forced_seams_ptr` (`forced_seam_count * 2` indices),
/// and optional `face_groups_ptr` (`face_group_count` indices) are valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn foil_unwrap(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    margin_px: u32,
    resolution: u32,
    fast: bool,
    straighten_strips: bool,
    axis_align_rects: bool,
    straighten_tolerance: f32,
    symmetry_x: bool,
    udim_tiles: u32,
    min_island_faces: u32,
    target_islands: u32,
    join_islands: f32,
    seam_bias: u8,
    orient_uvs: bool,
    stack_repeats: bool,
    organic_mode: bool,
    use_quad_loops: bool,
) -> FoilResult {
    match catch_unwind(AssertUnwindSafe(|| {
        let ffi_cfg = FoilUnwrapConfig {
            margin_px,
            resolution,
            fast,
            straighten_strips,
            axis_align_rects,
            straighten_tolerance,
            symmetry_x,
            udim_tiles,
            min_island_faces,
            target_islands,
            join_islands,
            seam_bias,
            orient_uvs,
            stack_repeats,
            organic_mode,
            use_quad_loops,
            ..FoilUnwrapConfig::default()
        };
        let core_cfg = match ffi_cfg.to_core_config_with_weights(vertex_count) {
            Ok(cfg) => cfg,
            Err(status) => return FoilResult::error(status),
        };
        unwrap_with_core_config(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            forced_seams_ptr,
            forced_seam_count,
            face_groups_ptr,
            face_group_count,
            &core_cfg,
        )
    })) {
        Ok(result) => result,
        Err(_) => FoilResult::error(FOIL_STATUS_PANIC),
    }
}

/// Unwraps and packs using an explicit `FoilUnwrapConfig` C struct with Advanced solver controls.
///
/// # Safety
/// All mesh buffer pointers must cover their declared element counts, and `config_ptr` must be
/// either null (uses defaults) or a valid pointer to `FoilUnwrapConfig`.
#[no_mangle]
pub unsafe extern "C" fn foil_unwrap_with_config(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    config_ptr: *const FoilUnwrapConfig,
) -> FoilResult {
    match catch_unwind(AssertUnwindSafe(|| {
        let ffi_cfg = if config_ptr.is_null() {
            FoilUnwrapConfig::default()
        } else {
            // SAFETY: Caller guarantees non-null `config_ptr` points to a valid `FoilUnwrapConfig`.
            unsafe { *config_ptr }
        };
        let core_cfg = match ffi_cfg.to_core_config_with_weights(vertex_count) {
            Ok(cfg) => cfg,
            Err(status) => return FoilResult::error(status),
        };
        unwrap_with_core_config(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            forced_seams_ptr,
            forced_seam_count,
            face_groups_ptr,
            face_group_count,
            &core_cfg,
        )
    })) {
        Ok(result) => result,
        Err(_) => FoilResult::error(FOIL_STATUS_PANIC),
    }
}

/// Frees the UV buffer allocated by `foil_unwrap` or `foil_pack_existing`.
///
/// # Safety
/// `result` must come from `foil_unwrap` or `foil_pack_existing` and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn foil_free_result(result: FoilResult) {
    if !result.uvs_ptr.is_null() && result.uvs_len > 0 {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(result.uvs_ptr, result.uvs_len);
        // SAFETY: `uvs_ptr` and `uvs_len` came from `Box::<[f32]>::into_raw`.
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

fn preview_seams_with_core_config(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    config: &UnwrapConfig,
) -> FoilSeamResult {
    let input = match build_mesh_input(
        positions_ptr,
        vertex_count,
        faces_ptr,
        face_count,
        forced_seams_ptr,
        forced_seam_count,
        face_groups_ptr,
        face_group_count,
    ) {
        Ok(input) => input,
        Err(status) => return FoilSeamResult::error(status),
    };

    let pairs = match preview_seams(&input, config) {
        Ok(pairs) => pairs,
        Err(_) => return FoilSeamResult::error(FOIL_STATUS_UNWRAP_ERROR),
    };

    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for [a, b] in pairs {
        flat.push(a as u32);
        flat.push(b as u32);
    }
    let boxed = flat.into_boxed_slice();
    let edges_len = boxed.len();
    let edges_ptr = if edges_len == 0 {
        Box::leak(boxed);
        std::ptr::null_mut()
    } else {
        Box::into_raw(boxed) as *mut u32
    };

    FoilSeamResult {
        edges_ptr,
        edges_len,
        status: FOIL_STATUS_OK,
    }
}

/// Runs segmentation-only seam prediction without SLIM flattening or packing.
///
/// # Safety
/// The caller must ensure input buffers match the provided lengths for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn foil_preview_seams(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    fast: bool,
    symmetry_x: bool,
    organic_mode: bool,
    use_quad_loops: bool,
) -> FoilSeamResult {
    match catch_unwind(AssertUnwindSafe(|| {
        let mut config = UnwrapConfig::default();
        config.fast_mode = fast;
        config.symmetry_x = symmetry_x;
        config.organic_mode = organic_mode;
        config.use_quad_loops = use_quad_loops;
        preview_seams_with_core_config(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            forced_seams_ptr,
            forced_seam_count,
            face_groups_ptr,
            face_group_count,
            &config,
        )
    })) {
        Ok(result) => result,
        Err(_) => FoilSeamResult::error(FOIL_STATUS_PANIC),
    }
}

/// Runs segmentation-only seam prediction using an explicit `FoilUnwrapConfig` C struct.
///
/// # Safety
/// Caller must ensure input buffers cover their declared lengths and `config_ptr` is valid or null.
#[no_mangle]
pub unsafe extern "C" fn foil_preview_seams_with_config(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    config_ptr: *const FoilUnwrapConfig,
) -> FoilSeamResult {
    match catch_unwind(AssertUnwindSafe(|| {
        let ffi_cfg = if config_ptr.is_null() {
            FoilUnwrapConfig::default()
        } else {
            // SAFETY: Caller guarantees non-null `config_ptr` points to a valid `FoilUnwrapConfig`.
            unsafe { *config_ptr }
        };
        let core_cfg = match ffi_cfg.to_core_config_with_weights(vertex_count) {
            Ok(cfg) => cfg,
            Err(status) => return FoilSeamResult::error(status),
        };
        preview_seams_with_core_config(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            forced_seams_ptr,
            forced_seam_count,
            face_groups_ptr,
            face_group_count,
            &core_cfg,
        )
    })) {
        Ok(result) => result,
        Err(_) => FoilSeamResult::error(FOIL_STATUS_PANIC),
    }
}

/// Frees the edge pair buffer allocated by `foil_preview_seams`.
///
/// # Safety
/// `result` must come from `foil_preview_seams` and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn foil_free_seams(result: FoilSeamResult) {
    if !result.edges_ptr.is_null() && result.edges_len > 0 {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(result.edges_ptr, result.edges_len);
        // SAFETY: `edges_ptr` and `edges_len` came from `Box::<[u32]>::into_raw` in `foil_preview_seams`.
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

/// Runs Hard-Surface segmentation (creases, bevel caps, planar/cylindrical patches) without SLIM
/// flattening or packing, returning per-triangle part IDs.
///
/// # Safety
/// Caller must ensure input buffers cover their declared lengths and `config_ptr` is valid or null.
#[no_mangle]
pub unsafe extern "C" fn foil_segment_parts_with_config(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    forced_seams_ptr: *const u32,
    forced_seam_count: usize,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    config_ptr: *const FoilUnwrapConfig,
) -> FoilPartResult {
    match catch_unwind(AssertUnwindSafe(|| {
        let ffi_cfg = if config_ptr.is_null() {
            FoilUnwrapConfig::default()
        } else {
            // SAFETY: Caller guarantees non-null `config_ptr` points to a valid `FoilUnwrapConfig`.
            unsafe { *config_ptr }
        };
        let core_cfg = match ffi_cfg.to_core_config_with_weights(vertex_count) {
            Ok(cfg) => cfg,
            Err(status) => return FoilPartResult::error(status),
        };
        let input = match build_mesh_input(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            forced_seams_ptr,
            forced_seam_count,
            face_groups_ptr,
            face_group_count,
        ) {
            Ok(input) => input,
            Err(status) => return FoilPartResult::error(status),
        };
        let (parts, part_count) = match segment_hard_surface_parts(&input, &core_cfg) {
            Ok(res) => res,
            Err(_) => return FoilPartResult::error(FOIL_STATUS_UNWRAP_ERROR),
        };
        let boxed = parts.into_boxed_slice();
        let parts_len = boxed.len();
        let parts_ptr = if parts_len == 0 {
            Box::leak(boxed);
            std::ptr::null_mut()
        } else {
            Box::into_raw(boxed) as *mut u32
        };
        FoilPartResult {
            parts_ptr,
            parts_len,
            part_count: part_count as u32,
            status: FOIL_STATUS_OK,
        }
    })) {
        Ok(result) => result,
        Err(_) => FoilPartResult::error(FOIL_STATUS_PANIC),
    }
}

/// Frees the part ID buffer allocated by `foil_segment_parts_with_config`.
///
/// # Safety
/// `result` must come from `foil_segment_parts_with_config` and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn foil_free_parts(result: FoilPartResult) {
    if !result.parts_ptr.is_null() && result.parts_len > 0 {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(result.parts_ptr, result.parts_len);
        // SAFETY: `parts_ptr` and `parts_len` came from `Box::<[u32]>::into_raw`.
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

/// Packs existing per-triangle-corner UVs without re-cutting seams.
///
/// # Safety
/// The caller must ensure `uvs_ptr` covers `face_count * 6` finite floats and all mesh pointers are valid.
#[no_mangle]
pub unsafe extern "C" fn foil_pack_existing(
    positions_ptr: *const f32,
    vertex_count: usize,
    faces_ptr: *const u32,
    face_count: usize,
    uvs_ptr: *const f32,
    face_groups_ptr: *const u32,
    face_group_count: usize,
    margin_px: u32,
    resolution: u32,
    fast: bool,
    axis_align_rects: bool,
    orient_uvs: bool,
    stack_repeats: bool,
    udim_tiles: u32,
) -> FoilResult {
    match catch_unwind(AssertUnwindSafe(|| {
        if uvs_ptr.is_null() || face_count == 0 {
            return FoilResult::error(FOIL_STATUS_INVALID_INPUT);
        }
        let Some(uv_floats_len) = face_count.checked_mul(6) else {
            return FoilResult::error(FOIL_STATUS_INVALID_INPUT);
        };
        let input = match build_mesh_input(
            positions_ptr,
            vertex_count,
            faces_ptr,
            face_count,
            std::ptr::null(),
            0,
            face_groups_ptr,
            face_group_count,
        ) {
            Ok(input) => input,
            Err(status) => return FoilResult::error(status),
        };
        // SAFETY: Caller guarantees `uvs_ptr` holds `face_count * 6` floats.
        let raw_uvs = unsafe { slice::from_raw_parts(uvs_ptr, uv_floats_len) };
        let mut existing_face_uvs = Vec::with_capacity(face_count);
        for chunk in raw_uvs.chunks_exact(6) {
            if !chunk.iter().all(|v| v.is_finite()) {
                return FoilResult::error(FOIL_STATUS_INVALID_INPUT);
            }
            existing_face_uvs.push([
                [chunk[0] as f64, chunk[1] as f64],
                [chunk[2] as f64, chunk[3] as f64],
                [chunk[4] as f64, chunk[5] as f64],
            ]);
        }

        let mut config = UnwrapConfig::default();
        config.margin_px = margin_px as usize;
        if resolution >= 64 {
            config.resolution = resolution as usize;
        }
        config.fast_mode = fast;
        config.axis_align_rects = axis_align_rects;
        config.orient_uvs = orient_uvs;
        config.stack_repeats = stack_repeats;
        config.udim_tiles = udim_tiles.max(1) as usize;

        let (uv_output, stats) = match pack_existing_uvs(&input, &existing_face_uvs, &config) {
            Ok(outcome) => outcome,
            Err(_) => return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR),
        };
        if uv_output.face_uvs.len() != face_count {
            return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
        }

        let mut flat_uvs = Vec::with_capacity(uv_floats_len);
        for &[i0, i1, i2] in &uv_output.face_uvs {
            let (Some(&u0), Some(&u1), Some(&u2)) = (
                uv_output.uvs.get(i0),
                uv_output.uvs.get(i1),
                uv_output.uvs.get(i2),
            ) else {
                return FoilResult::error(FOIL_STATUS_UNWRAP_ERROR);
            };
            flat_uvs.extend_from_slice(&[
                u0[0] as f32,
                u0[1] as f32,
                u1[0] as f32,
                u1[1] as f32,
                u2[0] as f32,
                u2[1] as f32,
            ]);
        }
        let boxed = flat_uvs.into_boxed_slice();
        let uvs_len = boxed.len();
        let uvs_ptr = Box::into_raw(boxed) as *mut f32;

        FoilResult {
            uvs_ptr,
            uvs_len,
            status: FOIL_STATUS_OK,
            chart_count: stats.chart_count as u32,
            udim_tiles_used: stats.udim_tiles_used as u32,
            pack_coverage: stats.pack_scale as f32,
            runtime_ms: stats.runtime_ms as f32,
            pct_over_1_5x: stats.pct_over_1_5x as f32,
            max_stretch: stats.max_stretch as f32,
        }
    })) {
        Ok(result) => result,
        Err(_) => FoilResult::error(FOIL_STATUS_PANIC),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube_mesh() -> ([f32; 24], [u32; 36], [u32; 12]) {
        #[rustfmt::skip]
        let positions: [f32; 24] = [
            -1.0, -1.0, -1.0,
             1.0, -1.0, -1.0,
             1.0,  1.0, -1.0,
            -1.0,  1.0, -1.0,
            -1.0, -1.0,  1.0,
             1.0, -1.0,  1.0,
             1.0,  1.0,  1.0,
            -1.0,  1.0,  1.0,
        ];
        #[rustfmt::skip]
        let faces: [u32; 36] = [
            0, 3, 2,  0, 2, 1, // -Z
            4, 5, 6,  4, 6, 7, // +Z
            0, 1, 5,  0, 5, 4, // -Y
            2, 3, 7,  2, 7, 6, // +Y
            0, 4, 7,  0, 7, 3, // -X
            1, 2, 6,  1, 6, 5, // +X
        ];
        let face_groups: [u32; 12] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
        (positions, faces, face_groups)
    }

    #[test]
    fn unwrap_cube_with_face_groups_succeeds() {
        let (positions, faces, face_groups) = cube_mesh();
        let result = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(result.status, FOIL_STATUS_OK);
        assert_eq!(result.udim_tiles_used, 1);
        assert!(result.chart_count >= 1);
        assert!(result.max_stretch >= 1.0 && result.max_stretch.is_finite());
        assert_eq!(result.uvs_len, 72);
        assert!(!result.uvs_ptr.is_null());

        let uvs = unsafe { slice::from_raw_parts(result.uvs_ptr, result.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        unsafe { foil_free_result(result) };
    }

    #[test]
    fn unwrap_cube_with_forced_seams_and_fast_mode_succeeds() {
        let (positions, faces, face_groups) = cube_mesh();
        let forced_seams: [u32; 4] = [0, 1, 4, 5];
        let result = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                forced_seams.as_ptr(),
                2,
                face_groups.as_ptr(),
                12,
                8,
                2048,
                true,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(result.status, FOIL_STATUS_OK);
        assert_eq!(result.uvs_len, 72);
        let uvs = unsafe { slice::from_raw_parts(result.uvs_ptr, result.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        unsafe { foil_free_result(result) };
    }

    #[test]
    fn unwrap_cube_classic_mode_succeeds() {
        let (positions, faces, face_groups) = cube_mesh();
        let result = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                false,
            )
        };
        assert_eq!(result.status, FOIL_STATUS_OK);
        assert_eq!(result.uvs_len, 72);
        let uvs = unsafe { slice::from_raw_parts(result.uvs_ptr, result.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        unsafe { foil_free_result(result) };
    }

    #[test]
    fn rejects_invalid_inputs_cleanly() {
        let (positions, faces, face_groups) = cube_mesh();

        // Null positions
        let r1 = unsafe {
            foil_unwrap(
                std::ptr::null(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(r1.status, FOIL_STATUS_INVALID_INPUT);
        assert!(r1.uvs_ptr.is_null());
        unsafe { foil_free_result(r1) };

        // Out-of-bounds vertex index
        let bad_faces: [u32; 3] = [0, 1, 99];
        let r2 = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                bad_faces.as_ptr(),
                1,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(r2.status, FOIL_STATUS_INVALID_INPUT);
        unsafe { foil_free_result(r2) };

        // Mismatched face_group_count
        let r3 = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                5,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(r3.status, FOIL_STATUS_INVALID_INPUT);
        unsafe { foil_free_result(r3) };
    }

    #[test]
    fn unwrap_cube_two_udim_tiles_returns_telemetry() {
        let (positions, faces, face_groups) = cube_mesh();
        let result = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                8,
                8192,
                false,
                true,
                true,
                3.5,
                true,
                2,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(result.status, FOIL_STATUS_OK);
        assert_eq!(result.uvs_len, 72);
        assert!(result.udim_tiles_used >= 1 && result.udim_tiles_used <= 2);
        let uvs = unsafe { slice::from_raw_parts(result.uvs_ptr, result.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 2.0));
        unsafe { foil_free_result(result) };
    }

    #[test]
    fn preview_seams_and_pack_existing_ffi_succeed() {
        let (positions, faces, face_groups) = cube_mesh();
        let seams = unsafe {
            foil_preview_seams(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(seams.status, FOIL_STATUS_OK);
        assert!(seams.edges_len >= 6 && seams.edges_len % 2 == 0);
        unsafe { foil_free_seams(seams) };

        let unwrapped = unsafe {
            foil_unwrap(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                4,
                1024,
                false,
                true,
                true,
                3.5,
                false,
                1,
                6,
                0,
                0.30,
                1,
                false,
                false,
                false,
                true,
            )
        };
        assert_eq!(unwrapped.status, FOIL_STATUS_OK);

        let repacked = unsafe {
            foil_pack_existing(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                unwrapped.uvs_ptr,
                face_groups.as_ptr(),
                12,
                8,
                2048,
                false,
                true,
                false,
                false,
                2,
            )
        };
        assert_eq!(repacked.status, FOIL_STATUS_OK);
        assert_eq!(repacked.uvs_len, 72);
        let uvs = unsafe { slice::from_raw_parts(repacked.uvs_ptr, repacked.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 2.0));

        unsafe {
            foil_free_result(unwrapped);
            foil_free_result(repacked);
        }
    }

    #[test]
    fn unwrap_with_config_applies_advanced_and_force_split() {
        let (positions, faces, face_groups) = cube_mesh();
        let mut cfg = FoilUnwrapConfig::default();
        cfg.hard_crease_deg = 30.0;
        cfg.bevel_cap_deg = 55.0;
        cfg.visibility_weight = 1.5;
        cfg.quad_loop_turn_penalty = 7.0;
        cfg.slim_iters = 16;
        cfg.coaxial_tube_merge = false;
        cfg.max_merge_stretch = 2.8;
        cfg.min_island_faces = 0;
        cfg.join_islands = 0.0;
        cfg.target_islands = 2;
        cfg.force_split_to_target = true;

        let res = unsafe {
            foil_unwrap_with_config(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                &cfg,
            )
        };
        assert_eq!(res.status, FOIL_STATUS_OK);
        assert!(res.chart_count >= 2, "expected >=2 charts, got {}", res.chart_count);
        let uvs = unsafe { slice::from_raw_parts(res.uvs_ptr, res.uvs_len) };
        assert!(uvs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        unsafe { foil_free_result(res) };
    }

    #[test]
    fn segment_parts_and_edge_weights_ffi_roundtrip() {
        let (positions, faces, face_groups) = cube_mesh();
        let weight_pairs: [u32; 2] = [0, 1];
        let weight_vals: [f32; 1] = [-1.0];
        let mut cfg = FoilUnwrapConfig::default();
        cfg.hard_crease_deg = 45.0;
        cfg.edge_weight_pairs_ptr = weight_pairs.as_ptr();
        cfg.edge_weight_values_ptr = weight_vals.as_ptr();
        cfg.edge_weight_count = 1;

        let parts = unsafe {
            foil_segment_parts_with_config(
                positions.as_ptr(),
                8,
                faces.as_ptr(),
                12,
                std::ptr::null(),
                0,
                face_groups.as_ptr(),
                12,
                &cfg,
            )
        };
        assert_eq!(parts.status, FOIL_STATUS_OK);
        assert_eq!(parts.parts_len, 12);
        assert!(parts.part_count >= 1);
        unsafe { foil_free_parts(parts) };
    }
}
