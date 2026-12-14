use foil_core::{unwrap_and_pack, MeshInput, UnwrapConfig};

fn signed_area_2d(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> f64 {
    0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
}

fn assert_valid_uv_output(mesh: &MeshInput, max_charts: Option<usize>) {
    let config = UnwrapConfig::default();
    let (out, stats) = unwrap_and_pack(mesh, &config).expect("unwrap_and_pack should succeed");
    assert_eq!(out.face_positions.len(), mesh.faces.len());
    assert_eq!(out.face_uvs.len(), mesh.faces.len());
    assert!(stats.chart_count >= 1);
    if let Some(limit) = max_charts {
        assert!(
            stats.chart_count <= limit,
            "expected <= {limit} charts, got {}",
            stats.chart_count
        );
    }
    for uv in &out.uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite());
        assert!(
            uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6,
            "UV out of bounds: {uv:?}"
        );
    }
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped or zero-area UV triangle: area={area}");
    }
}

#[test]
fn cube_unwraps_cleanly() {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = vec![
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ];
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        Some(6),
    );
}

#[test]
fn torus_genus_1_unwraps_flip_free() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        Some(8),
    );
}

#[test]
fn closed_octahedron_and_non_manifold_fin() {
    let positions = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.5, 0.9, 0.5], // non-manifold fin apex
    ];
    let faces = vec![
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        [0, 2, 6], // non-manifold fin attached to edge (0, 2)
    ];
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        None,
    );
}

#[test]
fn forced_seams_splits_smooth_mesh_along_requested_edges() {
    // Coplanar 2x2 quad grid (8 triangles, 0 deg dihedral angle everywhere).
    let mut positions = Vec::new();
    for row in 0..=2 {
        for col in 0..=2 {
            positions.push([col as f64, row as f64, 0.0]);
        }
    }
    let mut faces = Vec::new();
    for row in 0..2 {
        for col in 0..2 {
            let v00 = row * 3 + col;
            let v10 = row * 3 + col + 1;
            let v11 = (row + 1) * 3 + col + 1;
            let v01 = (row + 1) * 3 + col;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    // Force a seam strictly down the middle column x=1: edges (1, 4) and (4, 7).
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: vec![[1, 4], [4, 7]],
        face_groups: Vec::new(),
    };
    let (out, stats) =
        unwrap_and_pack(&mesh, &UnwrapConfig::default()).expect("forced_seams unwrap should succeed");
    assert!(
        stats.chart_count >= 2,
        "expected forced center seam to split plane into >= 2 charts, got {}",
        stats.chart_count
    );
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle on forced_seams test: area={area}");
    }
}

#[test]
fn fast_mode_unwraps_flip_free() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let config = UnwrapConfig {
        fast_mode: true,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("fast_mode should succeed");
    assert!(stats.chart_count >= 1);
    for uv in &out.uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite());
        assert!(uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6);
    }
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle in fast_mode: area={area}");
    }
}

#[test]
fn face_groups_prevent_quad_diagonal_cuts() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut quad_id = 0u32;
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
            face_groups.push(quad_id);
            face_groups.push(quad_id);
            quad_id += 1;
        }
    }
    let mesh = MeshInput {
        positions,
        faces: faces.clone(),
        forced_seams: Vec::new(),
        face_groups: face_groups.clone(),
    };
    let (out, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default())
        .expect("face_groups unwrap should succeed");

    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle in face_groups test: area={area}");
    }
    for quad_index in 0..(faces.len() / 2) {
        let tri_a = quad_index * 2;
        let tri_b = quad_index * 2 + 1;
        // Shared diagonal vertices are v00 (tri_a[0] vs tri_b[0]) and v11 (tri_a[2] vs tri_b[1]).
        for (corner_a, corner_b) in [(0, 0), (2, 1)] {
            let uv_a = out.uvs[out.face_uvs[tri_a][corner_a]];
            let uv_b = out.uvs[out.face_uvs[tri_b][corner_b]];
            let dist = ((uv_a[0] - uv_b[0]).powi(2) + (uv_a[1] - uv_b[1]).powi(2)).sqrt();
            assert!(
                dist < 1e-6,
                "Quad {quad_index} diagonal split across UV charts: dist={dist}"
            );
        }
    }
}

fn cube_mesh() -> MeshInput {
    MeshInput {
        positions: vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        faces: vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn assert_uvs_finite_and_in_unit_square(uvs: &[[f64; 2]]) {
    for uv in uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite(), "non-finite UV: {uv:?}");
        assert!(
            uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6,
            "UV out of bounds: {uv:?}"
        );
    }
}

#[test]
fn non_finite_vertex_is_rejected_with_its_index() {
    for bad_coordinate in [f64::NAN, f64::INFINITY] {
        let mut mesh = cube_mesh();
        mesh.positions[5][1] = bad_coordinate;
        let error = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap_err();
        assert!(error.contains("Vertex 5"), "unexpected message: {error}");
    }
}

#[test]
fn out_of_range_indices_are_rejected() {
    let mut bad_face = cube_mesh();
    bad_face.faces[3] = [4, 6, 8];
    let error = unwrap_and_pack(&bad_face, &UnwrapConfig::default()).unwrap_err();
    assert!(error.contains("Face 3"), "unexpected message: {error}");

    let mut bad_seam = cube_mesh();
    bad_seam.forced_seams = vec![[0, 1], [2, 99]];
    let error = unwrap_and_pack(&bad_seam, &UnwrapConfig::default()).unwrap_err();
    assert!(error.contains("Forced seam 1"), "unexpected message: {error}");
}

#[test]
fn zero_area_faces_do_not_panic() {
    // Zero-size charts cannot be placed, so this is the case that reaches the grid fallback.
    let mesh = MeshInput {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        faces: vec![[0, 1, 2], [1, 2, 3]],
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (out, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default())
        .expect("collinear faces should still return");
    assert_eq!(out.face_uvs.len(), 2);
    assert_uvs_finite_and_in_unit_square(&out.uvs);
}

#[test]
fn oversized_margin_still_returns_uvs_in_the_unit_square() {
    let config = UnwrapConfig {
        margin_px: 600,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&cube_mesh(), &config)
        .expect("an oversized margin should not fail");
    assert_eq!(out.face_uvs.len(), 12);
    assert!(stats.chart_count >= 1);
    assert_uvs_finite_and_in_unit_square(&out.uvs);
}

#[test]
fn margin_scales_with_resolution() {
    let at_1024 = UnwrapConfig {
        margin_px: 16,
        ..UnwrapConfig::default()
    };
    let at_256 = UnwrapConfig {
        margin_px: 4,
        resolution: 256,
        ..UnwrapConfig::default()
    };
    let (wide, _) = unwrap_and_pack(&cube_mesh(), &at_1024).unwrap();
    let (scaled, _) = unwrap_and_pack(&cube_mesh(), &at_256).unwrap();
    assert_eq!(wide.uvs, scaled.uvs);
    let (narrow, _) = unwrap_and_pack(&cube_mesh(), &UnwrapConfig::default()).unwrap();
    assert_ne!(narrow.uvs, wide.uvs);
}

fn torus_mesh(major_steps: usize, minor_steps: usize) -> MeshInput {
    let major_radius = 0.7;
    let minor_radius = 0.25;
    let mut positions = Vec::new();
    for major_index in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (major_index as f64) / (major_steps as f64);
        for minor_index in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (minor_index as f64) / (minor_steps as f64);
            let radial = major_radius + minor_radius * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_radius * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for major_index in 0..major_steps {
        let next_major = (major_index + 1) % major_steps;
        for minor_index in 0..minor_steps {
            let next_minor = (minor_index + 1) % minor_steps;
            let corner_00 = major_index * minor_steps + minor_index;
            let corner_10 = next_major * minor_steps + minor_index;
            let corner_11 = next_major * minor_steps + next_minor;
            let corner_01 = major_index * minor_steps + next_minor;
            faces.push([corner_00, corner_10, corner_11]);
            faces.push([corner_00, corner_11, corner_01]);
        }
    }
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn scaled_and_moved(mesh: &MeshInput, factor: f64, offset: f64) -> MeshInput {
    let mut moved = mesh.clone();
    for position in &mut moved.positions {
        for coordinate in position.iter_mut() {
            *coordinate = *coordinate * factor + offset;
        }
    }
    moved
}

#[test]
fn size_and_place_of_the_mesh_do_not_change_the_charts() {
    let reference_mesh = torus_mesh(48, 24);
    let config = UnwrapConfig::default();
    let (_, reference_stats) = unwrap_and_pack(&reference_mesh, &config).unwrap();

    for (factor, offset) in [(0.001, 0.0), (1000.0, 0.0), (1.0, 50.0), (0.001, 50.0)] {
        let variant_mesh = scaled_and_moved(&reference_mesh, factor, offset);
        let (variant_output, variant_stats) = unwrap_and_pack(&variant_mesh, &config).unwrap();
        // Rounding in the scale step can move a seam by a few edges on a mesh this regular, so
        // the count may differ by a chart or two. Before normalization the 0.001 case went
        // from 14 charts to 25.
        let allowed_drift = (reference_stats.chart_count / 4).max(2);
        assert!(
            variant_stats.chart_count.abs_diff(reference_stats.chart_count) <= allowed_drift,
            "chart count went from {} to {} at scale {factor}, offset {offset}",
            reference_stats.chart_count,
            variant_stats.chart_count
        );
        assert_eq!(
            variant_output.positions, variant_mesh.positions,
            "the output must carry the caller's positions, not the normalized ones"
        );
    }
}

#[test]
fn mesh_with_no_extent_does_not_panic() {
    let mesh = MeshInput {
        positions: vec![[2.0, 2.0, 2.0]; 3],
        faces: vec![[0, 1, 2]],
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (output, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert!(output.uvs.iter().flatten().all(|coordinate| coordinate.is_finite()));
}

/// A flat sheet of quads where every quad owns its four vertices, the way exporters write a
/// mesh that has one normal or one UV island per polygon.
fn sheet_with_private_vertices(quads_per_side: usize) -> MeshInput {
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    for row in 0..quads_per_side {
        for column in 0..quads_per_side {
            let first_vertex = positions.len();
            let left = column as f64;
            let bottom = row as f64;
            positions.push([left, bottom, 0.0]);
            positions.push([left + 1.0, bottom, 0.0]);
            positions.push([left + 1.0, bottom + 1.0, 0.0]);
            positions.push([left, bottom + 1.0, 0.0]);
            faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
            faces.push([first_vertex, first_vertex + 2, first_vertex + 3]);
        }
    }
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

#[test]
fn repeated_vertices_at_one_place_are_welded_into_one_chart() {
    let mesh = sheet_with_private_vertices(6);
    let (output, stats) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert_eq!(stats.chart_count, 1, "a flat welded sheet is one chart");
    assert_eq!(output.positions, mesh.positions);
    assert_eq!(output.face_positions, mesh.faces);
    assert_eq!(output.face_uvs.len(), mesh.faces.len());

    let unwelded_config = UnwrapConfig {
        weld_positions: false,
        ..UnwrapConfig::default()
    };
    let (_, unwelded_stats) = unwrap_and_pack(&mesh, &unwelded_config).unwrap();
    assert_eq!(unwelded_stats.chart_count, 36, "without welding every quad is its own chart");
}

#[test]
fn welding_keeps_a_face_whose_corners_share_one_place() {
    let mut mesh = sheet_with_private_vertices(2);
    let first_vertex = mesh.positions.len();
    mesh.positions.push([0.0, 0.0, 0.0]);
    mesh.positions.push([0.0, 0.0, 0.0]);
    mesh.positions.push([1.0, 0.0, 0.0]);
    mesh.faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
    let (output, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert_eq!(output.face_uvs.len(), mesh.faces.len());
    assert!(output.uvs.iter().flatten().all(|coordinate| coordinate.is_finite()));
}

#[test]
fn stacked_copies_of_one_face_unwrap_without_pairing() {
    let copy_count = 3000;
    let mut positions = Vec::with_capacity(copy_count * 3);
    let mut faces = Vec::with_capacity(copy_count);
    for copy_index in 0..copy_count {
        positions.push([0.0, 0.0, 0.0]);
        positions.push([1.0, 0.0, 0.0]);
        positions.push([0.0, 1.0, 0.0]);
        let first_vertex = copy_index * 3;
        faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (uv_output, stats) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).expect("stacked copies unwrap");
    assert_eq!(stats.chart_count, copy_count);
    assert_eq!(uv_output.face_uvs.len(), copy_count);
}

#[test]
fn curved_quad_strip_rectifies_to_axis_aligned_rectangle() {
    let cols = 16usize;
    let rows = 2usize;
    let mut positions = Vec::new();
    let radius = 1.0f64;
    let arc_angle = 1.15 * std::f64::consts::PI;
    for row_j in 0..=rows {
        let z = (row_j as f64) * 0.25;
        for col_i in 0..=cols {
            let theta = arc_angle * (col_i as f64) / (cols as f64);
            // Slightly tapered/curved strip to test rectification and aspect ratio.
            let r = radius + 0.04 * (row_j as f64);
            positions.push([r * theta.cos(), r * theta.sin(), z]);
        }
    }

    let stride = cols + 1;
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;
    for row_j in 0..rows {
        for col_i in 0..cols {
            let v00 = row_j * stride + col_i;
            let v10 = v00 + 1;
            let v01 = (row_j + 1) * stride + col_i;
            let v11 = v01 + 1;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
            face_groups.push(gid);
            face_groups.push(gid);
            gid += 1;
        }
    }

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        straighten_strips: true,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("quad strip should unwrap");
    assert_eq!(stats.chart_count, 1, "expected a single continuous quad strip chart");
    assert!(
        stats.rectified_chart_count >= 1,
        "expected quad strip to be rectified"
    );
    assert_uvs_finite_and_in_unit_square(&out.uvs);

    // Every quad boundary edge (non-diagonal edges within each quad group) must be axis-aligned.
    for quad_idx in 0..(rows * cols) {
        let t0 = out.face_uvs[quad_idx * 2];
        let t1 = out.face_uvs[quad_idx * 2 + 1];
        // Quads were triangulated as [v00, v10, v11] and [v00, v11, v01].
        let q_verts = [t0[0], t0[1], t0[2], t1[2]];
        for e in 0..4 {
            let a = out.uvs[q_verts[e]];
            let b = out.uvs[q_verts[(e + 1) % 4]];
            let du = (a[0] - b[0]).abs();
            let dv = (a[1] - b[1]).abs();
            assert!(
                du < 1e-5 || dv < 1e-5,
                "quad {quad_idx} edge {e} is not axis-aligned: du={du:.6}, dv={dv:.6}"
            );
        }
    }
}

#[test]
fn beveled_capped_cylinder_separates_cap_and_unrolls_wall() {
    let seg = 20usize;
    let mut profile: Vec<(f64, f64)> = vec![
        (0.25, 0.0),
        (0.55, 0.0),
        (0.80, 0.0),
    ];
    let mut r = 0.80f64;
    let mut z = 0.0f64;
    for angle_deg in [22.5f64, 45.0, 67.5] {
        let a = angle_deg.to_radians();
        r += 0.12 * a.cos();
        z += 0.12 * a.sin();
        profile.push((r, z));
    }
    let wall_top = 2.0f64;
    let wall_rings = 6usize;
    for step in 1..=wall_rings {
        let wz = z + (wall_top - z) * (step as f64) / (wall_rings as f64);
        profile.push((r, wz));
    }

    let mut positions = Vec::new();
    let center_idx = 0usize;
    positions.push([0.0, 0.0, 0.0]);
    for &(pr, pz) in &profile {
        for s in 0..seg {
            let theta = 2.0 * std::f64::consts::PI * (s as f64) / (seg as f64);
            positions.push([pr * theta.cos(), pr * theta.sin(), pz]);
        }
    }

    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;

    // Bottom center triangle fan (outward normal = -Z).
    for s in 0..seg {
        let next_s = (s + 1) % seg;
        faces.push([center_idx, 1 + next_s, 1 + s]);
        face_groups.push(gid);
        gid += 1;
    }

    // Quad rings from inner cap -> bevel -> cylinder wall.
    for ring_i in 0..(profile.len() - 1) {
        let base_a = 1 + ring_i * seg;
        let base_b = 1 + (ring_i + 1) * seg;
        for s in 0..seg {
            let next_s = (s + 1) % seg;
            let a = base_a + s;
            let b = base_a + next_s;
            let c = base_b + next_s;
            let d = base_b + s;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            face_groups.push(gid);
            face_groups.push(gid);
            gid += 1;
        }
    }

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let (out, stats) =
        unwrap_and_pack(&mesh, &UnwrapConfig::default()).expect("beveled cup cylinder unwraps");
    assert!(
        stats.bevel_caps_split >= 1,
        "expected beveled cap split, got {}",
        stats.bevel_caps_split
    );
    assert_eq!(
        stats.chart_count, 2,
        "expected separated bottom cap + unrolled wall (2 charts), got {}",
        stats.chart_count
    );
    assert!(
        stats.rectified_chart_count >= 1,
        "expected unrolled wall to rectify, got {}",
        stats.rectified_chart_count
    );
    assert_uvs_finite_and_in_unit_square(&out.uvs);
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "flipped triangle on beveled cylinder: area={area}");
    }
}

#[test]
fn quad_dominant_strip_with_end_tris_rectifies() {
    let cols = 12usize;
    let mut positions = Vec::new();
    let radius = 1.0f64;
    let arc = 0.85 * std::f64::consts::PI;
    for row in 0..=1 {
        let z = row as f64 * 0.30;
        for col in 0..=cols {
            let theta = arc * (col as f64) / (cols as f64);
            positions.push([radius * theta.cos(), radius * theta.sin(), z]);
        }
    }
    let left_tip_idx = positions.len();
    positions.push([radius * (-0.15f64).cos(), radius * (-0.15f64).sin(), 0.15]);
    let right_tip_idx = positions.len();
    let right_theta = arc + 0.15;
    positions.push([radius * right_theta.cos(), radius * right_theta.sin(), 0.15]);

    let stride = cols + 1;
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;
    for col in 0..cols {
        let v00 = col;
        let v10 = col + 1;
        let v01 = stride + col;
        let v11 = v01 + 1;
        faces.push([v00, v10, v11]);
        faces.push([v00, v11, v01]);
        face_groups.push(gid);
        face_groups.push(gid);
        gid += 1;
    }
    // Two end-cap triangles sharing left edge (v_top=stride, v_bot=0) and right edge (v_bot=cols, v_top=stride+cols)
    faces.push([0, stride, left_tip_idx]);
    face_groups.push(gid);
    gid += 1;
    faces.push([stride + cols, cols, right_tip_idx]);
    face_groups.push(gid);

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        straighten_strips: true,
        straighten_tolerance: 3.5,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("quad-dominant strip unwraps");
    assert_eq!(stats.chart_count, 1);
    assert!(
        stats.rectified_chart_count >= 1,
        "expected quad-dominant strip with end tris to rectify"
    );
    assert_uvs_finite_and_in_unit_square(&out.uvs);
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "flipped triangle in quad-dominant strip: area={area}");
    }
}

#[test]
fn symmetry_x_places_seam_on_mirror_plane() {
    // Smooth elliptic cylinder symmetric across X = 0 (seam naturally prefers X=0 mirror plane).
    let seg = 16usize;
    let rings = 6usize;
    let mut positions = Vec::new();
    for r_idx in 0..=rings {
        let z = r_idx as f64 * 0.3;
        for s in 0..seg {
            let theta = 2.0 * std::f64::consts::PI * (s as f64) / (seg as f64);
            // Offset centroid slightly along +Y to check local X=0 handling cleanly.
            positions.push([0.8 * theta.sin(), 2.0 + 0.8 * theta.cos(), z]);
        }
    }
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;
    for r_idx in 0..rings {
        let base_a = r_idx * seg;
        let base_b = (r_idx + 1) * seg;
        for s in 0..seg {
            let next_s = (s + 1) % seg;
            let a = base_a + s;
            let b = base_a + next_s;
            let c = base_b + next_s;
            let d = base_b + s;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            face_groups.push(gid);
            face_groups.push(gid);
            gid += 1;
        }
    }
    let mesh = MeshInput {
        positions: positions.clone(),
        faces: faces.clone(),
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        symmetry_x: true,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("symmetric cylinder unwraps");
    assert_eq!(stats.chart_count, 1);

    // Check which longitudinal edge (connecting ring 0..rings) was cut into duplicated UVs.
    let mut split_x0_edges = 0usize;
    for tri_i in 0..out.face_positions.len() {
        let fp = out.face_positions[tri_i];
        let fu = out.face_uvs[tri_i];
        let _ = (fp, fu);
    }
    // Map undirected edge (orig va, orig vb) -> list of UV pairs per triangle
    let mut edge_uvs: std::collections::HashMap<(usize, usize), Vec<([f64; 2], [f64; 2])>> =
        std::collections::HashMap::new();
    for tri_i in 0..faces.len() {
        let fp = out.face_positions[tri_i];
        let fu = out.face_uvs[tri_i];
        for c in 0..3 {
            let va = fp[c];
            let vb = fp[(c + 1) % 3];
            let ua = out.uvs[fu[c]];
            let ub = out.uvs[fu[(c + 1) % 3]];
            let (key, pair) = if va < vb { ((va, vb), (ua, ub)) } else { ((vb, va), (ub, ua)) };
            edge_uvs.entry(key).or_default().push(pair);
        }
    }
    for ((va, vb), pairs) in edge_uvs {
        if pairs.len() == 2 {
            let d0 = ((pairs[0].0[0] - pairs[1].0[0]).powi(2)
                + (pairs[0].0[1] - pairs[1].0[1]).powi(2))
            .sqrt();
            if d0 > 1e-4 && positions[va][0].abs() < 1e-6 && positions[vb][0].abs() < 1e-6 {
                split_x0_edges += 1;
            }
        }
    }
    assert!(
        split_x0_edges >= rings,
        "expected symmetry_x=true to place longitudinal seam on X=0 plane, found {split_x0_edges} split edges"
    );
}

#[test]
fn resolution_8k_margin_scaling() {
    let at_8k = UnwrapConfig {
        margin_px: 64,
        resolution: 8192,
        ..UnwrapConfig::default()
    };
    let at_1k = UnwrapConfig {
        margin_px: 8,
        resolution: 1024,
        ..UnwrapConfig::default()
    };
    let (uv_8k, _) = unwrap_and_pack(&cube_mesh(), &at_8k).unwrap();
    let (uv_1k, _) = unwrap_and_pack(&cube_mesh(), &at_1k).unwrap();
    assert_eq!(uv_8k.uvs, uv_1k.uvs);

    let zero_margin = UnwrapConfig {
        margin_px: 0,
        resolution: 8192,
        ..UnwrapConfig::default()
    };
    let (uv_zero, _) = unwrap_and_pack(&cube_mesh(), &zero_margin).unwrap();
    assert_ne!(uv_zero.uvs, uv_8k.uvs);
}

#[test]
fn udim_two_tile_packing_spans_tiles_without_bleed() {
    let mut mesh = cube_mesh();
    // Create 8 disconnected flat quads so multi-tile packing naturally spreads across tiles.
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    for q in 0..8usize {
        let ox = (q as f64) * 3.0;
        let base = q * 4;
        positions.push([ox, 0.0, 0.0]);
        positions.push([ox + 1.0, 0.0, 0.0]);
        positions.push([ox + 1.0, 1.0, 0.0]);
        positions.push([ox, 1.0, 0.0]);
        faces.push([base, base + 1, base + 2]);
        faces.push([base, base + 2, base + 3]);
        face_groups.push(q as u32);
        face_groups.push(q as u32);
    }
    let _ = &mut mesh;
    let multi_quad = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        udim_tiles: 2,
        margin_px: 16,
        resolution: 1024,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&multi_quad, &config).expect("2-tile UDIM unwrap succeeds");
    assert_eq!(stats.udim_tiles_used, 2, "expected both UDIM tiles 1001 and 1002 used");

    let mut in_tile_0 = 0usize;
    let mut in_tile_1 = 0usize;
    for tri in &out.face_uvs {
        let us = [out.uvs[tri[0]][0], out.uvs[tri[1]][0], out.uvs[tri[2]][0]];
        let vs = [out.uvs[tri[0]][1], out.uvs[tri[1]][1], out.uvs[tri[2]][1]];
        assert!(vs.iter().all(|&v| v > 0.0 && v < 1.0), "V out of tile 0..1: {vs:?}");
        if us.iter().all(|&u| u > 0.0 && u < 1.0) {
            in_tile_0 += 1;
        } else if us.iter().all(|&u| u > 1.0 && u < 2.0) {
            in_tile_1 += 1;
        } else {
            panic!("triangle bleeds across UDIM tile boundary: u={us:?}");
        }
    }
    assert!(in_tile_0 > 0 && in_tile_1 > 0, "expected faces in both UDIM tiles");
}

#[test]
fn min_island_faces_and_target_islands_eliminate_confetti() {
    // Displaced bumpy UV sphere (~24x16 quads) that induces localized high curvature ridges.
    let lon_steps = 24usize;
    let lat_steps = 14usize;
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();

    for lat in 0..=lat_steps {
        let phi = std::f64::consts::PI * (0.08 + 0.84 * (lat as f64) / (lat_steps as f64));
        for lon in 0..lon_steps {
            let theta = 2.0 * std::f64::consts::PI * (lon as f64) / (lon_steps as f64);
            let bump = 1.0
                + 0.22 * (4.0 * theta).sin() * (3.0 * phi).sin()
                + 0.14 * (6.0 * theta + 2.0 * phi).cos();
            let r = bump;
            positions.push([
                r * phi.sin() * theta.cos(),
                r * phi.sin() * theta.sin(),
                r * phi.cos(),
            ]);
        }
    }

    let mut gid = 0u32;
    for lat in 0..lat_steps {
        let row_a = lat * lon_steps;
        let row_b = (lat + 1) * lon_steps;
        for lon in 0..lon_steps {
            let nlon = (lon + 1) % lon_steps;
            let a = row_a + lon;
            let b = row_a + nlon;
            let c = row_b + nlon;
            let d = row_b + lon;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
            face_groups.push(gid);
            face_groups.push(gid);
            gid += 1;
        }
    }

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups: face_groups.clone(),
    };

    let cfg = UnwrapConfig {
        min_island_faces: 6,
        target_islands: 6,
        join_islands: 0.45,
        seam_bias: 2,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &cfg).expect("displaced bumpy sphere unwraps");
    assert_uvs_finite_and_in_unit_square(&out.uvs);

    // Count connected UV islands in quad groups
    let mut edge_tris: std::collections::HashMap<(usize, usize), Vec<usize>> =
        std::collections::HashMap::new();
    for (ti, tri) in out.face_positions.iter().enumerate() {
        for c in 0..3 {
            let a = tri[c];
            let b = tri[(c + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_tris.entry(key).or_default().push(ti);
        }
    }
    let mut vis = vec![false; out.face_uvs.len()];
    let mut q = std::collections::VecDeque::new();
    let mut island_poly_counts = Vec::new();
    for seed in 0..vis.len() {
        if vis[seed] {
            continue;
        }
        vis[seed] = true;
        q.push_back(seed);
        let mut polys = std::collections::HashSet::new();
        while let Some(fi) = q.pop_front() {
            polys.insert(face_groups[fi]);
            let fp = out.face_positions[fi];
            let fu = out.face_uvs[fi];
            for c in 0..3 {
                let va = fp[c];
                let vb = fp[(c + 1) % 3];
                let key = if va < vb { (va, vb) } else { (vb, va) };
                if let Some(nbrs) = edge_tris.get(&key) {
                    for &nf in nbrs {
                        if vis[nf] {
                            continue;
                        }
                        let nfp = out.face_positions[nf];
                        let nfu = out.face_uvs[nf];
                        let find_uv = |v: usize| -> Option<[f64; 2]> {
                            for k in 0..3 {
                                if nfp[k] == v {
                                    return Some(out.uvs[nfu[k]]);
                                }
                            }
                            None
                        };
                        if let (Some(nua), Some(nub)) = (find_uv(va), find_uv(vb)) {
                            let ua = out.uvs[fu[c]];
                            let ub = out.uvs[fu[(c + 1) % 3]];
                            if ((ua[0] - nua[0]).powi(2) + (ua[1] - nua[1]).powi(2)) < 1e-8
                                && ((ub[0] - nub[0]).powi(2) + (ub[1] - nub[1]).powi(2)) < 1e-8
                            {
                                vis[nf] = true;
                                q.push_back(nf);
                            }
                        }
                    }
                }
            }
        }
        island_poly_counts.push(polys.len());
    }

    let sub_4 = island_poly_counts.iter().filter(|&&c| c < 4).count();
    assert_eq!(sub_4, 0, "expected 0 sub-4-quad shards, got {:?}", island_poly_counts);
    assert!(
        stats.chart_count <= 8,
        "expected target_islands=6 to keep charts <= 8, got {}",
        stats.chart_count
    );
}

#[test]
fn orient_uvs_aligns_world_z_with_v() {
    // Vertical quad strip facing +Y with +Z up.
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let cols = 6usize;
    for r in 0..=1 {
        let z = r as f64 * 1.0;
        for c in 0..=cols {
            let x = c as f64 * 0.5;
            positions.push([x, 0.0, z]);
        }
    }
    let stride = cols + 1;
    for c in 0..cols {
        let v00 = c;
        let v10 = c + 1;
        let v01 = stride + c;
        let v11 = v01 + 1;
        faces.push([v00, v10, v11]);
        faces.push([v00, v11, v01]);
        face_groups.push(c as u32);
        face_groups.push(c as u32);
    }

    let mesh = MeshInput {
        positions: positions.clone(),
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        orient_uvs: true,
        straighten_strips: false,
        ..UnwrapConfig::default()
    };
    let (out, _) = unwrap_and_pack(&mesh, &config).expect("orient_uvs strip unwraps");

    // Vertical edges connecting z=0 to z=1 (ignoring diagonal edges) should point strictly toward +V.
    let mut du_sum = 0.0f64;
    let mut dv_sum = 0.0f64;
    for (ti, fu) in out.face_uvs.iter().enumerate() {
        let fp = out.face_positions[ti];
        for c in 0..3 {
            let va = fp[c];
            let vb = fp[(c + 1) % 3];
            let dx = (positions[vb][0] - positions[va][0]).abs();
            let dz = positions[vb][2] - positions[va][2];
            if dx < 1e-6 && dz > 0.5 {
                let ua = out.uvs[fu[c]];
                let ub = out.uvs[fu[(c + 1) % 3]];
                du_sum += (ub[0] - ua[0]).abs();
                dv_sum += ub[1] - ua[1];
            }
        }
    }
    assert!(
        dv_sum > 0.1 && du_sum < 1e-4,
        "expected world +Z vertical edges to align with +V: du_sum={du_sum:.6}, dv_sum={dv_sum:.4}"
    );
}

#[test]
fn stack_repeats_packs_congruent_duplicates_together() {
    // Build 4 identical disconnected 2x2 curved patches translated apart.
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;

    for copy_idx in 0..4usize {
        let ox = copy_idx as f64 * 4.0;
        let base_v = positions.len();
        for j in 0..=2 {
            for i in 0..=2 {
                let x = ox + i as f64 * 0.6;
                let y = j as f64 * 0.6;
                let z = 0.08 * ((i as f64 - 1.0).powi(2) + (j as f64 - 1.0).powi(2));
                positions.push([x, y, z]);
            }
        }
        for j in 0..2 {
            for i in 0..2 {
                let v00 = base_v + j * 3 + i;
                let v10 = v00 + 1;
                let v01 = v00 + 3;
                let v11 = v01 + 1;
                faces.push([v00, v10, v11]);
                faces.push([v00, v11, v01]);
                face_groups.push(gid);
                face_groups.push(gid);
                gid += 1;
            }
        }
    }

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let no_stack = UnwrapConfig {
        stack_repeats: false,
        ..UnwrapConfig::default()
    };
    let stacked = UnwrapConfig {
        stack_repeats: true,
        ..UnwrapConfig::default()
    };

    let (out_normal, _) = unwrap_and_pack(&mesh, &no_stack).unwrap();
    let (out_stacked, s_stacked) = unwrap_and_pack(&mesh, &stacked).unwrap();
    assert_eq!(s_stacked.chart_count, 4);

    let patch_uv_area = |uv_out: &foil_core::UvOutput, copy_idx: usize| -> f64 {
        let mut sum = 0.0f64;
        for tri in &uv_out.face_uvs[copy_idx * 8..(copy_idx + 1) * 8] {
            sum += signed_area_2d(uv_out.uvs[tri[0]], uv_out.uvs[tri[1]], uv_out.uvs[tri[2]]).abs();
        }
        sum
    };
    let patch_area_normal = patch_uv_area(&out_normal, 0);
    let patch_area_stacked = patch_uv_area(&out_stacked, 0);
    assert!(
        patch_area_stacked > patch_area_normal * 3.0,
        "stacking 4 identical islands should boost per-island UV area ~4x (normal={patch_area_normal:.4}, stacked={patch_area_stacked:.4})"
    );
    // All 4 copies should share the exact same UV bounding box centroid when stacked.
    let patch_bbox = |uv_out: &foil_core::UvOutput, copy_idx: usize| -> ([f64; 2], [f64; 2]) {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for tri in &uv_out.face_uvs[copy_idx * 8..(copy_idx + 1) * 8] {
            for &vi in tri {
                lo[0] = lo[0].min(uv_out.uvs[vi][0]);
                lo[1] = lo[1].min(uv_out.uvs[vi][1]);
                hi[0] = hi[0].max(uv_out.uvs[vi][0]);
                hi[1] = hi[1].max(uv_out.uvs[vi][1]);
            }
        }
        (lo, hi)
    };
    let (ref_lo, ref_hi) = patch_bbox(&out_stacked, 0);
    for copy_idx in 1..4usize {
        let (lo, hi) = patch_bbox(&out_stacked, copy_idx);
        assert!(
            (lo[0] - ref_lo[0]).abs() < 0.02
                && (lo[1] - ref_lo[1]).abs() < 0.02
                && (hi[0] - ref_hi[0]).abs() < 0.02
                && (hi[1] - ref_hi[1]).abs() < 0.02,
            "copy {copy_idx} bbox ({lo:?}..{hi:?}) should stack onto leader bbox ({ref_lo:?}..{ref_hi:?})"
        );
    }
    assert_uvs_finite_and_in_unit_square(&out_stacked.uvs);
}

#[test]
fn preview_seams_and_pack_existing_succeed() {
    let cube = cube_mesh();
    let seams = foil_core::preview_seams(&cube, &UnwrapConfig::default()).expect("preview_seams ok");
    assert!(seams.len() >= 5, "cube should predict at least 5 seam edges");

    let (unwrapped, _) = unwrap_and_pack(&cube, &UnwrapConfig::default()).unwrap();
    let existing_tri_uvs: Vec<[[f64; 2]; 3]> = unwrapped
        .face_uvs
        .iter()
        .map(|&[a, b, c]| [unwrapped.uvs[a], unwrapped.uvs[b], unwrapped.uvs[c]])
        .collect();
    let repack_cfg = UnwrapConfig {
        udim_tiles: 2,
        resolution: 2048,
        ..UnwrapConfig::default()
    };
    let (repacked, stats) =
        foil_core::pack_existing_uvs(&cube, &existing_tri_uvs, &repack_cfg).expect("repack ok");
    assert_eq!(repacked.face_uvs.len(), cube.faces.len());
    assert!(stats.max_stretch >= 1.0 && stats.max_stretch.is_finite());
    assert!(repacked.uvs.iter().all(|uv| uv[0] >= 0.0 && uv[0] <= 2.0 && uv[1] >= 0.0 && uv[1] <= 1.0));
}

#[test]
fn organic_mode_t_tube_cuts_symmetric_quad_loops() {
    use std::collections::{HashMap, HashSet};

    // Build a watertight, pure-quad, X-symmetric T-branch organic surface mesh:
    // trunk ix in -1..=0, iy in -1..=0, iz in 0..9; arms ix in -6..=5, iy in -1..=0, iz in 5..7.
    let mut occ: HashSet<[i32; 3]> = HashSet::new();
    for ix in -1..=0 {
        for iy in -1..=0 {
            for iz in 0..9 {
                occ.insert([ix, iy, iz]);
            }
        }
    }
    for ix in -6..=5 {
        for iy in -1..=0 {
            for iz in 5..7 {
                occ.insert([ix, iy, iz]);
            }
        }
    }

    let mut vert_map: HashMap<[i32; 3], usize> = HashMap::new();
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut get_v = |c: [i32; 3]| -> usize {
        if let Some(&id) = vert_map.get(&c) {
            id
        } else {
            let id = positions.len();
            vert_map.insert(c, id);
            positions.push([c[0] as f64, c[1] as f64, c[2] as f64]);
            id
        }
    };

    // Outward quad definitions per cube face normal.
    let dirs: [([i32; 3], [[i32; 3]; 4]); 6] = [
        ([1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        ([-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]),
        ([0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]),
        ([0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
        ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        ([0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
    ];

    let mut quads: Vec<[usize; 4]> = Vec::new();
    let mut adj: Vec<HashSet<usize>> = Vec::new();
    for &[ix, iy, iz] in &occ {
        for &(dn, ref corners) in &dirs {
            if !occ.contains(&[ix + dn[0], iy + dn[1], iz + dn[2]]) {
                let q = [
                    get_v([ix + corners[0][0], iy + corners[0][1], iz + corners[0][2]]),
                    get_v([ix + corners[1][0], iy + corners[1][1], iz + corners[1][2]]),
                    get_v([ix + corners[2][0], iy + corners[2][1], iz + corners[2][2]]),
                    get_v([ix + corners[3][0], iy + corners[3][1], iz + corners[3][2]]),
                ];
                let max_v = q.iter().copied().max().unwrap_or(0);
                while adj.len() <= max_v {
                    adj.push(HashSet::new());
                }
                for k in 0..4 {
                    let a = q[k];
                    let b = q[(k + 1) % 4];
                    adj[a].insert(b);
                    adj[b].insert(a);
                }
                quads.push(q);
            }
        }
    }

    // Laplacian smooth twice so geometry has rounded organic curvature without hard 90° box creases.
    for _ in 0..2 {
        let prev = positions.clone();
        for v in 0..positions.len() {
            if !adj[v].is_empty() {
                let mut acc = [0.0; 3];
                for &u in &adj[v] {
                    acc[0] += prev[u][0];
                    acc[1] += prev[u][1];
                    acc[2] += prev[u][2];
                }
                let n = adj[v].len() as f64;
                positions[v] = [
                    0.5 * prev[v][0] + 0.5 * acc[0] / n,
                    0.5 * prev[v][1] + 0.5 * acc[1] / n,
                    0.5 * prev[v][2] + 0.5 * acc[2] / n,
                ];
            }
        }
    }

    let mut faces = Vec::with_capacity(quads.len() * 2);
    let mut face_groups = Vec::with_capacity(quads.len() * 2);
    for (gid, &q) in quads.iter().enumerate() {
        faces.push([q[0], q[1], q[2]]);
        faces.push([q[0], q[2], q[3]]);
        face_groups.push(gid as u32);
        face_groups.push(gid as u32);
    }

    let mesh = MeshInput {
        positions: positions.clone(),
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let config = UnwrapConfig {
        organic_mode: true,
        symmetry_x: true,
        straighten_strips: false,
        min_island_faces: 6,
        seam_bias: 2,
        ..UnwrapConfig::default()
    };

    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("organic unwrap succeeds");
    assert_uvs_finite_and_in_unit_square(&out.uvs);
    assert!(stats.chart_count >= 2 && stats.chart_count <= 20, "unexpected chart_count={}", stats.chart_count);

    // Check valence-4 quad-loop alignment of produced seams.
    let mut quad_edge_faces: HashMap<(usize, usize), Vec<(usize, [f64; 2], [f64; 2])>> = HashMap::new();
    for (ti, fp) in out.face_positions.iter().enumerate() {
        let fu = out.face_uvs[ti];
        for c in 0..3 {
            let va = fp[c];
            let vb = fp[(c + 1) % 3];
            let ua = out.uvs[fu[c]];
            let ub = out.uvs[fu[(c + 1) % 3]];
            let k = if va <= vb { (va, vb) } else { (vb, va) };
            let (qa, qb) = if va <= vb { (ua, ub) } else { (ub, ua) };
            quad_edge_faces.entry(k).or_default().push((ti / 2, qa, qb));
        }
    }

    let mut seam_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut vert_seams: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut vert_quads: HashMap<usize, HashSet<usize>> = HashMap::new();
    for (qi, q) in quads.iter().enumerate() {
        for &v in q {
            vert_quads.entry(v).or_default().insert(qi);
        }
    }
    for (ekey, inc) in &quad_edge_faces {
        if inc.len() == 2 && inc[0].0 != inc[1].0 {
            let d2a = (inc[0].1[0] - inc[1].1[0]).powi(2) + (inc[0].1[1] - inc[1].1[1]).powi(2);
            let d2b = (inc[0].2[0] - inc[1].2[0]).powi(2) + (inc[0].2[1] - inc[1].2[1]).powi(2);
            if d2a > 1e-8 || d2b > 1e-8 {
                seam_edges.insert(*ekey);
                vert_seams.entry(ekey.0).or_default().push(*ekey);
                vert_seams.entry(ekey.1).or_default().push(*ekey);
            }
        }
    }

    let mut v4_total = 0usize;
    let mut v4_straight = 0usize;
    for (v, es) in &vert_seams {
        if adj[*v].len() == 4 && vert_quads[v].len() == 4 && es.len() == 2 {
            v4_total += 1;
            let q0 = &quad_edge_faces[&es[0]];
            let q1 = &quad_edge_faces[&es[1]];
            if q0.iter().all(|a| q1.iter().all(|b| a.0 != b.0)) {
                v4_straight += 1;
            }
        }
    }
    let align_pct = if v4_total > 0 {
        100.0 * v4_straight as f64 / v4_total as f64
    } else {
        100.0
    };
    assert!(
        align_pct >= 88.0,
        "expected >= 88% valence-4 quad-loop alignment in organic_mode, got {align_pct:.1}% ({v4_straight}/{v4_total})"
    );
}

#[test]
fn triangulated_curved_strip_rectifies_in_hard_surface_mode() {
    let cols = 16usize;
    let rows = 2usize;
    let mut positions = Vec::new();
    let radius = 1.0f64;
    let arc_angle = 1.15 * std::f64::consts::PI;
    for row_j in 0..=rows {
        let z = (row_j as f64) * 0.25;
        for col_i in 0..=cols {
            let theta = arc_angle * (col_i as f64) / (cols as f64);
            let r = radius + 0.06 * (row_j as f64);
            positions.push([r * theta.cos(), r * theta.sin(), z]);
        }
    }
    let stride = cols + 1;
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;
    for row_j in 0..rows {
        for col_i in 0..cols {
            let v00 = row_j * stride + col_i;
            let v10 = v00 + 1;
            let v11 = (row_j + 1) * stride + col_i + 1;
            let v01 = (row_j + 1) * stride + col_i;
            faces.push([v00, v10, v11]);
            face_groups.push(gid);
            gid += 1;
            faces.push([v00, v11, v01]);
            face_groups.push(gid);
            gid += 1;
        }
    }

    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };

    let measure_aa_fraction = |out: &foil_core::UvOutput| -> f64 {
        let mut edge_counts: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        let mut edge_uvs: std::collections::HashMap<(usize, usize), ([f64; 2], [f64; 2])> =
            std::collections::HashMap::new();
        for (fi, tri) in out.face_positions.iter().enumerate() {
            let tri_uv = out.face_uvs[fi];
            for c in 0..3 {
                let va = tri[c];
                let vb = tri[(c + 1) % 3];
                let key = if va < vb { (va, vb) } else { (vb, va) };
                *edge_counts.entry(key).or_default() += 1;
                edge_uvs
                    .entry(key)
                    .or_insert((out.uvs[tri_uv[c]], out.uvs[tri_uv[(c + 1) % 3]]));
            }
        }
        let mut bnd_len = 0.0f64;
        let mut aa_len = 0.0f64;
        let tan_3 = 3.0f64.to_radians().tan();
        for (key, cnt) in edge_counts {
            if cnt != 1 {
                continue;
            }
            let (u0, u1) = edge_uvs[&key];
            let du = (u1[0] - u0[0]).abs();
            let dv = (u1[1] - u0[1]).abs();
            let elen = (du * du + dv * dv).sqrt();
            if elen > 1e-8 {
                bnd_len += elen;
                if du <= tan_3 * dv || dv <= tan_3 * du {
                    aa_len += elen;
                }
            }
        }
        if bnd_len > 1e-12 {
            aa_len / bnd_len
        } else {
            0.0
        }
    };

    let hs_cfg = UnwrapConfig {
        use_quad_loops: true,
        straighten_strips: true,
        axis_align_rects: true,
        ..UnwrapConfig::default()
    };
    let (hs_out, hs_stats) = unwrap_and_pack(&mesh, &hs_cfg).expect("hard-surface strip unwraps");
    assert_uvs_finite_and_in_unit_square(&hs_out.uvs);
    assert_eq!(hs_stats.chart_count, 1);
    assert_eq!(hs_stats.rectified_chart_count, 1);
    let hs_aa = measure_aa_fraction(&hs_out);
    assert!(
        hs_aa >= 0.90,
        "expected triangulated curved strip to rectify axis-aligned in hard-surface mode, got {:.3}",
        hs_aa
    );

    let classic_cfg = UnwrapConfig {
        use_quad_loops: false,
        straighten_strips: true,
        axis_align_rects: true,
        ..UnwrapConfig::default()
    };
    let (cl_out, cl_stats) = unwrap_and_pack(&mesh, &classic_cfg).expect("classic strip unwraps");
    assert_uvs_finite_and_in_unit_square(&cl_out.uvs);
    assert_eq!(cl_stats.chart_count, 1);
    assert_eq!(cl_stats.rectified_chart_count, 0);
    let cl_aa = measure_aa_fraction(&cl_out);
    assert!(
        cl_aa < 0.70,
        "expected classic mode to leave triangulated curved strip unrectified, got {:.3}",
        cl_aa
    );
}

#[test]
fn oversized_thin_curved_ribbon_splits_for_higher_pack_coverage() {
    let cols = 64usize;
    let rows = 1usize;
    let mut positions = Vec::new();
    let radius = 1.0f64;
    let arc_angle = 1.45 * std::f64::consts::PI;
    for row_j in 0..=rows {
        let z = (row_j as f64) * 0.10;
        for col_i in 0..=cols {
            let theta = arc_angle * (col_i as f64) / (cols as f64);
            let r = radius + 0.04 * (row_j as f64);
            positions.push([r * theta.cos(), r * theta.sin(), z]);
        }
    }
    let stride = cols + 1;
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut gid = 0u32;
    for row_j in 0..rows {
        for col_i in 0..cols {
            let v00 = row_j * stride + col_i;
            let v10 = v00 + 1;
            let v11 = (row_j + 1) * stride + col_i + 1;
            let v01 = (row_j + 1) * stride + col_i;
            faces.push([v00, v10, v11]);
            face_groups.push(gid);
            gid += 1;
            faces.push([v00, v11, v01]);
            face_groups.push(gid);
            gid += 1;
        }
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };

    let hs_cfg = UnwrapConfig {
        use_quad_loops: true,
        straighten_strips: true,
        axis_align_rects: true,
        ..UnwrapConfig::default()
    };
    let (hs_out, hs_stats) = unwrap_and_pack(&mesh, &hs_cfg).expect("hs ribbon unwraps");
    assert_uvs_finite_and_in_unit_square(&hs_out.uvs);
    assert!(
        hs_stats.chart_count >= 2 && hs_stats.chart_count <= 4,
        "expected oversized ribbon to split into 2..4 charts, got {}",
        hs_stats.chart_count
    );
    assert_eq!(hs_stats.rectified_chart_count, hs_stats.chart_count);

    let classic_cfg = UnwrapConfig {
        use_quad_loops: false,
        straighten_strips: true,
        axis_align_rects: true,
        ..UnwrapConfig::default()
    };
    let (cl_out, cl_stats) = unwrap_and_pack(&mesh, &classic_cfg).expect("classic ribbon unwraps");
    assert_uvs_finite_and_in_unit_square(&cl_out.uvs);
    assert_eq!(cl_stats.chart_count, 1);
    assert!(
        hs_stats.pack_scale > cl_stats.pack_scale * 1.4,
        "expected splitting oversized ribbon to raise pack_scale materially: hs={:.3} vs classic={:.3}",
        hs_stats.pack_scale,
        cl_stats.pack_scale
    );
}

#[test]
fn balanced_split_produces_equal_quads_and_respects_ratio() {
    // 6x4 quad grid (24 quads, 48 triangles)
    let make_grid = |nx: usize, ny: usize| -> MeshInput {
        let mut positions = Vec::new();
        for y in 0..=ny {
            for x in 0..=nx {
                positions.push([x as f64, y as f64, 0.0]);
            }
        }
        let mut faces = Vec::new();
        let mut face_groups = Vec::new();
        let mut gid = 0u32;
        for y in 0..ny {
            for x in 0..nx {
                let i0 = y * (nx + 1) + x;
                let i1 = i0 + 1;
                let i2 = i0 + (nx + 2);
                let i3 = i0 + (nx + 1);
                faces.push([i0, i1, i2]);
                faces.push([i0, i2, i3]);
                face_groups.push(gid);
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
    };

    let uv_islands = |uv_out: &foil_core::UvOutput| -> Vec<Vec<usize>> {
        let nf = uv_out.face_uvs.len();
        let mut by_uv_v: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
        for (fi, &tri) in uv_out.face_uvs.iter().enumerate() {
            for uv_i in tri {
                by_uv_v.entry(uv_i).or_default().push(fi);
            }
        }
        let mut seen = vec![false; nf];
        let mut comps = Vec::new();
        for start in 0..nf {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let mut comp = Vec::new();
            let mut q = std::collections::VecDeque::from([start]);
            while let Some(cur) = q.pop_front() {
                comp.push(cur);
                for &uv_i in &uv_out.face_uvs[cur] {
                    if let Some(nbrs) = by_uv_v.get(&uv_i) {
                        for &nb in nbrs {
                            if !seen[nb] {
                                seen[nb] = true;
                                q.push_back(nb);
                            }
                        }
                    }
                }
            }
            comps.push(comp);
        }
        comps
    };

    let grid = make_grid(6, 4);
    let mut cfg = UnwrapConfig {
        min_island_faces: 0,
        join_islands: 0.0,
        coaxial_tube_merge: false,
        target_islands: 2,
        force_split_to_target: true,
        split_balance: 0.85,
        split_ratio: 0.50,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&grid, &cfg).expect("50/50 split");
    assert_eq!(stats.chart_count, 2);
    let charts = uv_islands(&out);
    assert_eq!(charts.len(), 2);
    let q_a = charts[0].len() / 2;
    let q_b = charts[1].len() / 2;
    assert!(
        q_a.abs_diff(q_b) <= 2,
        "expected near-equal quads for 0.5 ratio, got {q_a} vs {q_b}"
    );

    // 8x4 quad grid (32 quads) with split_ratio = 0.25 -> ~8 and ~24 quads
    let wide = make_grid(8, 4);
    cfg.split_ratio = 0.25;
    let (out_r, stats_r) = unwrap_and_pack(&wide, &cfg).expect("25/75 split");
    assert_eq!(stats_r.chart_count, 2);
    let charts_r = uv_islands(&out_r);
    assert_eq!(charts_r.len(), 2);
    let small_q = (charts_r[0].len() / 2).min(charts_r[1].len() / 2);
    let large_q = (charts_r[0].len() / 2).max(charts_r[1].len() / 2);
    assert!(
        small_q.abs_diff(8) <= 2 && large_q.abs_diff(24) <= 2,
        "expected ~8 / ~24 quads for 0.25 ratio, got {small_q} / {large_q}"
    );
}

#[test]
fn seam_guidance_weights_protect_and_attract() {
    // Open cylinder (8x4 quads): protect one meridian side (x > 0.5), attract opposite (x < -0.5)
    let segs = 12usize;
    let rings = 4usize;
    let mut positions = Vec::new();
    for r in 0..=rings {
        for s in 0..segs {
            let a = (s as f64) * 2.0 * std::f64::consts::PI / (segs as f64);
            positions.push([a.cos(), a.sin(), r as f64]);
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
            faces.push([a, c, d]);
            face_groups.push(gid);
            face_groups.push(gid);
            gid += 1;
        }
    }
    let mut edge_weights = Vec::new();
    let mut prot_edges = std::collections::HashSet::new();
    let mut attr_edges = std::collections::HashSet::new();
    for tri in &faces {
        for k in 0..3 {
            let va = tri[k];
            let vb = tri[(k + 1) % 3];
            let mx = 0.5 * (positions[va][0] + positions[vb][0]);
            let key = if va <= vb { [va, vb] } else { [vb, va] };
            if mx > 0.6 {
                edge_weights.push((key, -1.0));
                prot_edges.insert(key);
            } else if mx < -0.85 {
                edge_weights.push((key, 1.0));
                attr_edges.insert(key);
            }
        }
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };
    let cfg = UnwrapConfig {
        edge_seam_weights: edge_weights,
        ..UnwrapConfig::default()
    };
    let seams = foil_core::preview_seams(&mesh, &cfg).expect("preview_seams succeeds");
    assert!(!seams.is_empty(), "open cylinder needs a meridian cut");
    for pair in &seams {
        assert!(
            !prot_edges.contains(pair),
            "seam cut crossed protected red edge {pair:?}"
        );
    }
    assert!(
        seams.iter().any(|pair| attr_edges.contains(pair)),
        "expected seam to prefer green attracted edges: got {seams:?}"
    );
}

#[test]
fn segment_hard_surface_parts_respects_crease_threshold() {
    // 4-sided beveled column: 45-degree chamfers around 4 main walls
    let segs = 8usize;
    let mut positions = Vec::new();
    for z in [0.0f64, 1.0] {
        for i in 0..segs {
            let a = (i as f64) * 2.0 * std::f64::consts::PI / (segs as f64);
            positions.push([a.cos(), a.sin(), z]);
        }
    }
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    for i in 0..segs {
        let j = (i + 1) % segs;
        let a = i;
        let b = j;
        let c = segs + j;
        let d = segs + i;
        faces.push([a, b, c]);
        faces.push([a, c, d]);
        face_groups.push(i as u32);
        face_groups.push(i as u32);
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        face_groups,
    };

    let low_thresh = UnwrapConfig {
        hard_crease_deg: 30.0,
        ..UnwrapConfig::default()
    };
    let high_thresh = UnwrapConfig {
        hard_crease_deg: 85.0,
        ..UnwrapConfig::default()
    };
    let (parts_low, count_low) =
        foil_core::segment_hard_surface_parts(&mesh, &low_thresh).expect("seg low");
    let (parts_high, count_high) =
        foil_core::segment_hard_surface_parts(&mesh, &high_thresh).expect("seg high");
    assert_eq!(parts_low.len(), mesh.faces.len());
    assert_eq!(parts_high.len(), mesh.faces.len());
    assert!(
        count_low > count_high,
        "expected 30° crease to produce more parts than 85°: {count_low} vs {count_high}"
    );
}
