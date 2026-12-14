#![forbid(unsafe_code)]

mod fast_hash;
pub mod bvh;
pub mod mesh;
pub mod organic;
pub mod pack;
pub mod parameterize;
pub mod quad_loops;
pub mod segment;
pub mod visibility;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInput {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    #[serde(default)]
    pub forced_seams: Vec<[usize; 2]>,
    #[serde(default)]
    pub face_groups: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UvOutput {
    pub positions: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub face_positions: Vec<[usize; 3]>,
    pub face_uvs: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapConfig {
    /// Gutter between islands, in texels of `resolution`. The packer caps it at 16 cells of
    /// its 1024 grid, which is 16 texels at 1024 and 2 texels at 128.
    pub margin_px: usize,
    /// Texture size the atlas is meant for. Packing always runs on a 1024 grid; this only
    /// converts `margin_px` so the gutter holds at the size you bake at.
    pub resolution: usize,
    pub sd_limit: f64,
    pub rays_per_edge: usize,
    pub max_split_depth: usize,
    #[serde(default)]
    pub fast_mode: bool,
    /// Treat vertices at exactly the same place as one vertex. Turn it off to keep every
    /// repeated vertex as a border.
    #[serde(default = "default_weld_positions")]
    pub weld_positions: bool,
    /// Dihedral angle (degrees) above which interior edges are hard-cut before disk cutting.
    #[serde(default = "default_hard_crease_deg")]
    pub hard_crease_deg: f64,
    /// Range sigma (degrees) for manifold-interior bilateral normal smoothing.
    #[serde(default = "default_normal_smooth_sigma_deg")]
    pub normal_smooth_sigma_deg: f64,
    /// Maximum neighbor normal angle (degrees) blended during bilateral normal smoothing.
    #[serde(default = "default_normal_smooth_max_deg")]
    pub normal_smooth_max_deg: f64,
    /// Minimum fraction of hard-crease edges to classify a component as CAD-like for normal-cone splitting.
    #[serde(default = "default_cad_sharp_ratio")]
    pub cad_sharp_ratio: f64,
    /// Normal cone angle limit (degrees) when splitting CAD-like components.
    #[serde(default = "default_cad_normal_cone_deg")]
    pub cad_normal_cone_deg: f64,
    /// Area-weighted mean Symmetric Dirichlet threshold above which large charts (>=24 tris) split.
    #[serde(default = "default_sd_mean_limit")]
    pub sd_mean_limit: f64,
    /// Maximum SLIM local-global iterations per chart.
    #[serde(default = "default_slim_iters")]
    pub slim_iters: usize,
    /// Straighten pure-quad or quad-dominant grids and strips into axis-aligned UV islands.
    #[serde(default = "default_straighten_strips")]
    pub straighten_strips: bool,
    /// Restrict rectified and rectangular islands to 0/90/180/270-degree packing rotations.
    #[serde(default = "default_axis_align_rects")]
    pub axis_align_rects: bool,
    /// Maximum allowed Symmetric Dirichlet mean stretch when accepting straightened strips.
    #[serde(default = "default_straighten_tolerance")]
    pub straighten_tolerance: f64,
    /// Bias seams toward local X=0 mirror plane and average mirrored edge costs.
    #[serde(default)]
    pub symmetry_x: bool,
    /// Number of UDIM tiles to pack across (1 = single [0, 1]^2 atlas).
    #[serde(default = "default_udim_tiles")]
    pub udim_tiles: usize,
    /// Hard minimum polygon count for manifold-adjacent islands after seam straightening (0 disables).
    #[serde(default = "default_min_island_faces")]
    pub min_island_faces: usize,
    /// Approximate target island count per connected manifold component (0 = auto).
    #[serde(default)]
    pub target_islands: usize,
    /// Aggressiveness (0.0..=1.0) of low-stretch adjacent island merging.
    #[serde(default = "default_join_islands")]
    pub join_islands: f64,
    /// Seam/stretch bias: 0 = Less Stretch, 1 = Balanced, 2 = Fewer Seams.
    #[serde(default = "default_seam_bias")]
    pub seam_bias: u8,
    /// Rotate islands before packing so world +Z (or +Y fallback) aligns with +V.
    #[serde(default)]
    pub orient_uvs: bool,
    /// Detect geometrically congruent islands and stack them onto shared UV coordinates.
    #[serde(default)]
    pub stack_repeats: bool,
    /// Use loop-first anatomical joint segmentation and quad-loop seam snapping for organic characters.
    #[serde(default)]
    pub organic_mode: bool,
    /// Use quad edge-loop routing and coaxial tube merging in Hard-Surface mode (false = Classic Legacy).
    #[serde(default = "default_use_quad_loops")]
    pub use_quad_loops: bool,
    /// Two-ring normal change (degrees) threshold for bevel-aware cap separation.
    #[serde(default = "default_bevel_cap_deg")]
    pub bevel_cap_deg: f64,
    /// Weight (`0.0..=2.0`) controlling how strongly seams hide in occluded areas.
    #[serde(default = "default_visibility_weight")]
    pub visibility_weight: f64,
    /// Penalty (`0.0..=10.0`) keeping seam routing locked onto valence-4 quad loops.
    #[serde(default = "default_quad_loop_turn_penalty")]
    pub quad_loop_turn_penalty: f64,
    /// Merge adjacent coaxial cylindrical sleeve charts when within stretch bounds.
    #[serde(default = "default_coaxial_tube_merge")]
    pub coaxial_tube_merge: bool,
    /// Maximum Symmetric Dirichlet mean stretch ceiling when merging charts or tubes.
    #[serde(default = "default_max_merge_stretch")]
    pub max_merge_stretch: f64,
    /// Force iterative best-split until at least `target_islands` charts exist (used by Pick Mode Split Selected).
    #[serde(default)]
    pub force_split_to_target: bool,
    /// Weight (`0.0..=1.0`) for equal-quad / ratio balance when splitting islands.
    #[serde(default = "default_split_balance")]
    pub split_balance: f64,
    /// Target fraction (`0.1..=0.9`) for primary child when splitting an island.
    #[serde(default = "default_split_ratio")]
    pub split_ratio: f64,
    /// Split orientation preference: 0=AutoLongest, 1=Horizontal, 2=Vertical, 3=Distortion.
    #[serde(default)]
    pub split_direction: u8,
    /// Enable hard-surface dihedral crease, normal-cone, and bevel-cap pre-segmentation.
    #[serde(default = "default_enable_hard_surface_segmentation")]
    pub enable_hard_surface_segmentation: bool,
    /// Optional per-edge `(vertex_pair, weight_in_-1_to_1)` seam guidance multipliers.
    #[serde(default)]
    pub edge_seam_weights: Vec<([usize; 2], f64)>,
}

fn default_split_balance() -> f64 {
    0.85
}

fn default_split_ratio() -> f64 {
    0.50
}

fn default_enable_hard_surface_segmentation() -> bool {
    true
}

fn default_use_quad_loops() -> bool {
    true
}

fn default_bevel_cap_deg() -> f64 {
    60.0
}

fn default_visibility_weight() -> f64 {
    1.0
}

fn default_quad_loop_turn_penalty() -> f64 {
    4.5
}

fn default_coaxial_tube_merge() -> bool {
    true
}

fn default_max_merge_stretch() -> f64 {
    3.8
}

fn default_weld_positions() -> bool {
    true
}

fn default_hard_crease_deg() -> f64 {
    45.0
}

fn default_normal_smooth_sigma_deg() -> f64 {
    18.0
}

fn default_normal_smooth_max_deg() -> f64 {
    35.0
}

fn default_cad_sharp_ratio() -> f64 {
    0.25
}

fn default_cad_normal_cone_deg() -> f64 {
    92.0
}

fn default_sd_mean_limit() -> f64 {
    3.8
}

fn default_slim_iters() -> usize {
    24
}

fn default_straighten_strips() -> bool {
    true
}

fn default_axis_align_rects() -> bool {
    true
}

fn default_straighten_tolerance() -> f64 {
    3.5
}

fn default_udim_tiles() -> usize {
    1
}

fn default_min_island_faces() -> usize {
    6
}

fn default_join_islands() -> f64 {
    0.30
}

fn default_seam_bias() -> u8 {
    1
}

impl Default for UnwrapConfig {
    fn default() -> Self {
        Self {
            margin_px: 4,
            resolution: 1024,
            sd_limit: 5.5,
            rays_per_edge: 24,
            max_split_depth: 4,
            fast_mode: false,
            weld_positions: true,
            hard_crease_deg: default_hard_crease_deg(),
            normal_smooth_sigma_deg: default_normal_smooth_sigma_deg(),
            normal_smooth_max_deg: default_normal_smooth_max_deg(),
            cad_sharp_ratio: default_cad_sharp_ratio(),
            cad_normal_cone_deg: default_cad_normal_cone_deg(),
            sd_mean_limit: default_sd_mean_limit(),
            slim_iters: default_slim_iters(),
            straighten_strips: default_straighten_strips(),
            axis_align_rects: default_axis_align_rects(),
            straighten_tolerance: default_straighten_tolerance(),
            symmetry_x: false,
            udim_tiles: default_udim_tiles(),
            min_island_faces: default_min_island_faces(),
            target_islands: 0,
            join_islands: default_join_islands(),
            seam_bias: default_seam_bias(),
            orient_uvs: false,
            stack_repeats: false,
            organic_mode: false,
            use_quad_loops: default_use_quad_loops(),
            bevel_cap_deg: default_bevel_cap_deg(),
            visibility_weight: default_visibility_weight(),
            quad_loop_turn_penalty: default_quad_loop_turn_penalty(),
            coaxial_tube_merge: default_coaxial_tube_merge(),
            max_merge_stretch: default_max_merge_stretch(),
            force_split_to_target: false,
            split_balance: default_split_balance(),
            split_ratio: default_split_ratio(),
            split_direction: 0,
            enable_hard_surface_segmentation: default_enable_hard_surface_segmentation(),
            edge_seam_weights: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapStats {
    pub chart_count: usize,
    pub pack_scale: f64,
    pub runtime_ms: f64,
    pub edge_count: usize,
    pub split_count: usize,
    #[serde(default)]
    pub manifold_component_count: usize,
    #[serde(default)]
    pub segment_chart_count: usize,
    #[serde(default)]
    pub pre_merge_chart_count: usize,
    #[serde(default)]
    pub absorbed_chart_count: usize,
    #[serde(default)]
    pub seg_mean_turn_deg: f64,
    #[serde(default)]
    pub seg_sharp_turn_pct: f64,
    #[serde(default)]
    pub post_slim_mean_turn_deg: f64,
    #[serde(default)]
    pub post_slim_sharp_turn_pct: f64,
    #[serde(default)]
    pub final_mean_turn_deg: f64,
    #[serde(default)]
    pub final_sharp_turn_pct: f64,
    #[serde(default)]
    pub chains_straightened: usize,
    #[serde(default)]
    pub rectified_chart_count: usize,
    #[serde(default)]
    pub bevel_caps_split: usize,
    #[serde(default)]
    pub cup_slits_cut: usize,
    #[serde(default = "default_udim_tiles")]
    pub udim_tiles_used: usize,
    #[serde(default)]
    pub pct_over_1_5x: f64,
    #[serde(default)]
    pub max_stretch: f64,
    #[serde(default)]
    pub prep_ms: f64,
    #[serde(default)]
    pub visibility_ms: f64,
    #[serde(default)]
    pub segment_ms: f64,
    #[serde(default)]
    pub parameterize_ms: f64,
    #[serde(default)]
    pub pack_ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
struct StageTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl StageTimer {
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        let now = std::time::Instant::now();
        let elapsed = (now - self.0).as_secs_f64() * 1000.0;
        self.0 = now;
        elapsed
    }
}

#[cfg(target_arch = "wasm32")]
struct StageTimer;

#[cfg(target_arch = "wasm32")]
impl StageTimer {
    fn start() -> Self {
        Self
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        0.0
    }
}

/// Rejects input the pipeline cannot handle, with a message that names the offending element.
fn validate_input(input: &MeshInput) -> Result<(), String> {
    let vertex_count = input.positions.len();
    for (vertex_index, position) in input.positions.iter().enumerate() {
        if !position.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(format!(
                "Vertex {vertex_index} has a NaN or infinite coordinate; pass finite positions"
            ));
        }
    }
    for (face_index, face) in input.faces.iter().enumerate() {
        if face.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Face {face_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    for (seam_index, seam) in input.forced_seams.iter().enumerate() {
        if seam.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Forced seam {seam_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    Ok(())
}

/// Returns a copy of the input moved to the origin and scaled so the farthest used vertex sits
/// at distance 1 from the bounding-box centre.
///
/// The pipeline has absolute tolerances (ray offsets, degenerate-area cutoffs), so without this
/// the same shape in millimetres and in metres gets different seams. UVs do not depend on the
/// size of the mesh, so the caller's positions go back into the output unchanged.
fn normalize_to_unit_size(input: &MeshInput) -> MeshInput {
    let mut lowest = [f64::INFINITY; 3];
    let mut highest = [f64::NEG_INFINITY; 3];
    for face in &input.faces {
        for &vertex_index in face {
            let position = input.positions[vertex_index];
            for axis in 0..3 {
                lowest[axis] = lowest[axis].min(position[axis]);
                highest[axis] = highest[axis].max(position[axis]);
            }
        }
    }
    let centre = [
        0.5 * lowest[0] + 0.5 * highest[0],
        0.5 * lowest[1] + 0.5 * highest[1],
        0.5 * lowest[2] + 0.5 * highest[2],
    ];
    let half_extent = (0..3)
        .map(|axis| 0.5 * highest[axis] - 0.5 * lowest[axis])
        .fold(0.0_f64, f64::max);
    if !(half_extent > 0.0 && half_extent.is_finite()) {
        return input.clone();
    }

    // Dividing by the half extent first keeps the distance below sqrt(3), so it cannot overflow.
    let to_box = |position: [f64; 3]| -> [f64; 3] {
        [
            (position[0] - centre[0]) / half_extent,
            (position[1] - centre[1]) / half_extent,
            (position[2] - centre[2]) / half_extent,
        ]
    };
    let mut farthest_sq = 0.0_f64;
    for face in &input.faces {
        for &vertex_index in face {
            farthest_sq = farthest_sq.max(mesh::norm_sq3(to_box(input.positions[vertex_index])));
        }
    }
    let farthest = farthest_sq.sqrt();
    if !(farthest > 0.0 && farthest.is_finite()) {
        return input.clone();
    }

    let mut normalized = input.clone();
    for position in &mut normalized.positions {
        let boxed = to_box(*position);
        *position = [boxed[0] / farthest, boxed[1] / farthest, boxed[2] / farthest];
    }
    normalized
}

/// Returns a copy of the input where vertices at exactly the same place share one index.
///
/// Exported meshes often repeat a vertex once per normal or per old UV island. Without welding
/// every repeat reads as an open border, so a model can fall apart into one chart per polygon.
/// A face that would collapse (two corners at one place) keeps its own vertices.
fn weld_coincident_positions_with_map(input: &MeshInput) -> (MeshInput, Vec<usize>) {
    let mut index_by_position: std::collections::HashMap<[u64; 3], usize> =
        std::collections::HashMap::with_capacity(input.positions.len());
    let mut welded_positions: Vec<[f64; 3]> = Vec::with_capacity(input.positions.len());
    let mut welded_index = Vec::with_capacity(input.positions.len());
    for position in &input.positions {
        // Adding 0.0 turns -0.0 into 0.0, so the two compare as one place.
        let key = [
            (position[0] + 0.0).to_bits(),
            (position[1] + 0.0).to_bits(),
            (position[2] + 0.0).to_bits(),
        ];
        let next_index = welded_positions.len();
        let index = *index_by_position.entry(key).or_insert(next_index);
        if index == next_index {
            welded_positions.push(*position);
        }
        welded_index.push(index);
    }
    if welded_positions.len() == input.positions.len() {
        return (input.clone(), (0..input.positions.len()).collect());
    }

    let mut welded_faces = Vec::with_capacity(input.faces.len());
    for face in &input.faces {
        let welded_face = [welded_index[face[0]], welded_index[face[1]], welded_index[face[2]]];
        let collapses = welded_face[0] == welded_face[1]
            || welded_face[1] == welded_face[2]
            || welded_face[0] == welded_face[2];
        if collapses {
            let first_private = welded_positions.len();
            for &vertex_index in face {
                welded_positions.push(input.positions[vertex_index]);
            }
            welded_faces.push([first_private, first_private + 1, first_private + 2]);
        } else {
            welded_faces.push(welded_face);
        }
    }
    let welded_seams = input
        .forced_seams
        .iter()
        .map(|seam| [welded_index[seam[0]], welded_index[seam[1]]])
        .collect();

    (
        MeshInput {
            positions: welded_positions,
            faces: welded_faces,
            forced_seams: welded_seams,
            face_groups: input.face_groups.clone(),
        },
        welded_index,
    )
}

fn prepare_mesh_with_weights(
    input: &MeshInput,
    config: &UnwrapConfig,
) -> mesh::PreparedMesh {
    let (pipeline_input, vert_map) = if config.weld_positions {
        let (welded, vmap) = weld_coincident_positions_with_map(input);
        (normalize_to_unit_size(&welded), Some(vmap))
    } else {
        (normalize_to_unit_size(input), None)
    };
    let mut prepared = mesh::PreparedMesh::from_input(&pipeline_input);
    if !config.edge_seam_weights.is_empty() {
        let vcount = input.positions.len();
        let mapped: Vec<([usize; 2], f64)> = config
            .edge_seam_weights
            .iter()
            .filter(|([a, b], _)| *a < vcount && *b < vcount)
            .map(|([a, b], w)| {
                let ma = vert_map.as_ref().map_or(*a, |m| m[*a]);
                let mb = vert_map.as_ref().map_or(*b, |m| m[*b]);
                ([ma, mb], *w)
            })
            .collect();
        prepared.apply_edge_seam_weights(&mapped);
    }
    prepared
}

fn count_manifold_components(prepared: &mesh::PreparedMesh) -> usize {
    let face_count = prepared.faces.len();
    let mut visited = vec![false; face_count];
    let mut comps = 0usize;
    let mut queue = std::collections::VecDeque::new();
    for seed in 0..face_count {
        if visited[seed] {
            continue;
        }
        comps += 1;
        visited[seed] = true;
        queue.push_back(seed);
        while let Some(fid) = queue.pop_front() {
            for corner in 0..3 {
                if let Some(nbr) = prepared.face_neighbors[fid][corner] {
                    if !visited[nbr] {
                        visited[nbr] = true;
                        queue.push_back(nbr);
                    }
                }
            }
        }
    }
    comps
}

pub fn unwrap_and_pack(
    input: &MeshInput,
    config: &UnwrapConfig,
) -> Result<(UvOutput, UnwrapStats), String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;

    let mut timer = StageTimer::start();
    // Weld on the input coordinates: scaling can round two distinct places to one.
    let prepared = prepare_mesh_with_weights(input, config);
    let manifold_component_count = count_manifold_components(&prepared);
    let prep_ms = timer.elapsed_ms_and_reset();

    let effective_rays = if config.fast_mode {
        config.rays_per_edge.min(12)
    } else {
        config.rays_per_edge
    };
    let edge_visibilities = visibility::compute_edge_visibility(&prepared, effective_rays);
    let mut cut_costs =
        visibility::compute_cut_costs_weighted(&prepared, &edge_visibilities, config.visibility_weight);
    if config.symmetry_x {
        visibility::apply_x_symmetry_seam_bias(&prepared, &mut cut_costs);
    }
    let visibility_ms = timer.elapsed_ms_and_reset();

    let (initial_charts, bevel_caps_split) = if config.organic_mode {
        organic::build_organic_disk_charts(&prepared, &edge_visibilities, &cut_costs, config)
    } else if config.use_quad_loops {
        let quad_graph =
            quad_loops::QuadLoopGraph::build_with_turn_penalty(&prepared, config.quad_loop_turn_penalty);
        let sym = quad_loops::XSymmetryMap::build(&prepared, config.symmetry_x);
        if sym.active {
            sym.symmetrize_scalar_edges(&mut cut_costs);
        }
        segment::build_disk_charts_with_quad_loops(
            &prepared,
            &cut_costs,
            config,
            Some((&quad_graph, &sym)),
        )
    } else {
        segment::build_disk_charts_with_stats(&prepared, &cut_costs, config)
    };
    let segment_chart_count = initial_charts.len();
    let mut seg_face_chart = vec![usize::MAX; prepared.faces.len()];
    for (cid, disk) in initial_charts.iter().enumerate() {
        for &fid in &disk.global_faces {
            seg_face_chart[fid] = cid;
        }
    }
    let (_, seg_mean_turn_deg, seg_sharp_turn_pct) =
        segment::measure_seam_jaggedness(&prepared, &seg_face_chart);
    let segment_ms = timer.elapsed_ms_and_reset();

    let param_out = parameterize::parameterize_charts(
        &prepared,
        initial_charts,
        &edge_visibilities,
        &cut_costs,
        config,
    );
    let parameterized_charts = param_out.charts;
    let parameterize_ms = timer.elapsed_ms_and_reset();

    let chart_count = parameterized_charts.len();
    let (mut uv_output, pack_scale, udim_tiles_used) =
        pack::pack_charts(&prepared, parameterized_charts, config);
    uv_output.positions.clone_from(&input.positions);
    uv_output.face_positions.clone_from(&input.faces);
    let pack_ms = timer.elapsed_ms_and_reset();
    let runtime_ms = prep_ms + visibility_ms + segment_ms + parameterize_ms + pack_ms;

    Ok((
        uv_output,
        UnwrapStats {
            chart_count,
            pack_scale,
            runtime_ms,
            edge_count: prepared.edges.len(),
            split_count: param_out.split_count,
            manifold_component_count,
            segment_chart_count,
            pre_merge_chart_count: param_out.pre_merge_chart_count,
            absorbed_chart_count: param_out.absorbed_chart_count,
            seg_mean_turn_deg,
            seg_sharp_turn_pct,
            post_slim_mean_turn_deg: param_out.post_slim_mean_turn_deg,
            post_slim_sharp_turn_pct: param_out.post_slim_sharp_turn_pct,
            final_mean_turn_deg: param_out.final_mean_turn_deg,
            final_sharp_turn_pct: param_out.final_sharp_turn_pct,
            chains_straightened: param_out.chains_straightened,
            rectified_chart_count: param_out.rectified_chart_count,
            bevel_caps_split,
            cup_slits_cut: param_out.cup_slits_cut,
            udim_tiles_used,
            pct_over_1_5x: param_out.pct_over_1_5x,
            max_stretch: param_out.max_stretch,
            prep_ms,
            visibility_ms,
            segment_ms,
            parameterize_ms,
            pack_ms,
        },
    ))
}

/// Runs seam segmentation without SLIM flattening or packing, returning unique original vertex
/// pairs `[v0, v1]` along predicted seams and internal meridian cuts.
pub fn preview_seams(input: &MeshInput, config: &UnwrapConfig) -> Result<Vec<[usize; 2]>, String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;

    let prepared = prepare_mesh_with_weights(input, config);
    let effective_rays = if config.fast_mode {
        config.rays_per_edge.min(12)
    } else {
        config.rays_per_edge
    };
    let edge_visibilities = visibility::compute_edge_visibility(&prepared, effective_rays);
    let mut cut_costs =
        visibility::compute_cut_costs_weighted(&prepared, &edge_visibilities, config.visibility_weight);
    if config.symmetry_x {
        visibility::apply_x_symmetry_seam_bias(&prepared, &mut cut_costs);
    }

    let (disks, _) = if config.organic_mode {
        organic::build_organic_disk_charts(&prepared, &edge_visibilities, &cut_costs, config)
    } else if config.use_quad_loops {
        let quad_graph =
            quad_loops::QuadLoopGraph::build_with_turn_penalty(&prepared, config.quad_loop_turn_penalty);
        let sym = quad_loops::XSymmetryMap::build(&prepared, config.symmetry_x);
        if sym.active {
            sym.symmetrize_scalar_edges(&mut cut_costs);
        }
        segment::build_disk_charts_with_quad_loops(
            &prepared,
            &cut_costs,
            config,
            Some((&quad_graph, &sym)),
        )
    } else {
        segment::build_disk_charts_with_stats(&prepared, &cut_costs, config)
    };
    let mut seam_pairs: std::collections::HashSet<[usize; 2]> = std::collections::HashSet::new();

    for disk in &disks {
        let mut local_counts: fast_hash::HashMap<(usize, usize), usize> =
            fast_hash::HashMap::default();
        let mut local_eids: fast_hash::HashMap<(usize, usize), usize> =
            fast_hash::HashMap::default();
        for (local_f, tri) in disk.local_faces.iter().enumerate() {
            let global_f = disk.global_faces[local_f];
            for corner in 0..3 {
                let va = tri[corner];
                let vb = tri[(corner + 1) % 3];
                let key = if va <= vb { (va, vb) } else { (vb, va) };
                *local_counts.entry(key).or_default() += 1;
                local_eids.insert(key, prepared.face_edge_indices[global_f][corner]);
            }
        }
        for (key, count) in local_counts {
            if count == 1 {
                let eid = local_eids[&key];
                let edge = &prepared.edges[eid];
                if !edge.is_locked_interior && !edge.is_boundary {
                    let orig_a = prepared.manifold_to_original.get(edge.vertex_a).copied().unwrap_or(edge.vertex_a);
                    let orig_b = prepared.manifold_to_original.get(edge.vertex_b).copied().unwrap_or(edge.vertex_b);
                    if orig_a != orig_b {
                        let pair = if orig_a < orig_b { [orig_a, orig_b] } else { [orig_b, orig_a] };
                        seam_pairs.insert(pair);
                    }
                }
            }
        }
    }

    let mut out: Vec<[usize; 2]> = seam_pairs.into_iter().collect();
    out.sort_unstable();
    Ok(out)
}

/// Runs hard-surface segmentation (creases, bevel caps, planar/cylindrical patches) without SLIM
/// flattening or packing, returning deterministic per-triangle part IDs and total part count.
pub fn segment_hard_surface_parts(
    input: &MeshInput,
    config: &UnwrapConfig,
) -> Result<(Vec<u32>, usize), String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;

    let mut seg_cfg = config.clone();
    seg_cfg.organic_mode = false;
    seg_cfg.enable_hard_surface_segmentation = true;

    let prepared = prepare_mesh_with_weights(input, &seg_cfg);
    let effective_rays = if seg_cfg.fast_mode {
        seg_cfg.rays_per_edge.min(12)
    } else {
        seg_cfg.rays_per_edge
    };
    let edge_visibilities = visibility::compute_edge_visibility(&prepared, effective_rays);
    let mut cut_costs = visibility::compute_cut_costs_weighted(
        &prepared,
        &edge_visibilities,
        seg_cfg.visibility_weight,
    );
    if seg_cfg.symmetry_x {
        visibility::apply_x_symmetry_seam_bias(&prepared, &mut cut_costs);
    }

    let (mut disks, _) = if seg_cfg.use_quad_loops {
        let quad_graph = quad_loops::QuadLoopGraph::build_with_turn_penalty(
            &prepared,
            seg_cfg.quad_loop_turn_penalty,
        );
        let sym = quad_loops::XSymmetryMap::build(&prepared, seg_cfg.symmetry_x);
        if sym.active {
            sym.symmetrize_scalar_edges(&mut cut_costs);
        }
        segment::build_disk_charts_with_quad_loops(
            &prepared,
            &cut_costs,
            &seg_cfg,
            Some((&quad_graph, &sym)),
        )
    } else {
        segment::build_disk_charts_with_stats(&prepared, &cut_costs, &seg_cfg)
    };

    disks.sort_by_key(|d| d.global_faces.iter().copied().min().unwrap_or(usize::MAX));
    let mut face_parts = vec![0u32; input.faces.len()];
    for (part_id, disk) in disks.iter().enumerate() {
        let pid = part_id as u32;
        for &fid in &disk.global_faces {
            if fid < face_parts.len() {
                face_parts[fid] = pid;
            }
        }
    }
    Ok((face_parts, disks.len()))
}

/// Packs pre-existing per-triangle-corner UVs without re-cutting seams, equalizing texel
/// density and respecting `axis_align_rects`, `orient_uvs`, `stack_repeats`, and UDIMs.
pub fn pack_existing_uvs(
    input: &MeshInput,
    existing_face_uvs: &[[[f64; 2]; 3]],
    config: &UnwrapConfig,
) -> Result<(UvOutput, UnwrapStats), String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;
    if existing_face_uvs.len() != input.faces.len() {
        return Err(format!(
            "existing_face_uvs length ({}) must match face count ({})",
            existing_face_uvs.len(),
            input.faces.len()
        ));
    }

    let mut timer = StageTimer::start();
    let prepared = prepare_mesh_with_weights(input, config);
    let manifold_component_count = count_manifold_components(&prepared);
    let prep_ms = timer.elapsed_ms_and_reset();

    let (charts, pct_over_1_5x, max_stretch) =
        parameterize::charts_from_existing_uvs(&prepared, existing_face_uvs, config);
    let parameterize_ms = timer.elapsed_ms_and_reset();

    let chart_count = charts.len();
    let (mut uv_output, pack_scale, udim_tiles_used) =
        pack::pack_charts(&prepared, charts, config);
    uv_output.positions.clone_from(&input.positions);
    uv_output.face_positions.clone_from(&input.faces);
    let pack_ms = timer.elapsed_ms_and_reset();

    Ok((
        uv_output,
        UnwrapStats {
            chart_count,
            pack_scale,
            runtime_ms: prep_ms + parameterize_ms + pack_ms,
            edge_count: prepared.edges.len(),
            split_count: 0,
            manifold_component_count,
            segment_chart_count: chart_count,
            pre_merge_chart_count: chart_count,
            absorbed_chart_count: 0,
            seg_mean_turn_deg: 0.0,
            seg_sharp_turn_pct: 0.0,
            post_slim_mean_turn_deg: 0.0,
            post_slim_sharp_turn_pct: 0.0,
            final_mean_turn_deg: 0.0,
            final_sharp_turn_pct: 0.0,
            chains_straightened: 0,
            rectified_chart_count: 0,
            bevel_caps_split: 0,
            cup_slits_cut: 0,
            udim_tiles_used,
            pct_over_1_5x,
            max_stretch,
            prep_ms,
            visibility_ms: 0.0,
            segment_ms: 0.0,
            parameterize_ms,
            pack_ms,
        },
    ))
}
