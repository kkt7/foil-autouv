from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import bmesh
import bpy
from mathutils import Vector
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import blender_addon
from blender_addon import checker, island_picker, overlays, properties, seam_paint, uv_viewport_edit


def _extract_uvs(mesh: bpy.types.Mesh) -> np.ndarray:
    uv_layer = mesh.uv_layers.active
    assert uv_layer is not None, "Expected an active UV layer after uv.autouv_unwrap"
    loop_count = len(mesh.loops)
    assert loop_count > 0, "Expected non-empty mesh loops"
    uvs = np.empty(loop_count * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    return uvs.reshape((loop_count, 2))


def _assert_valid_uvs(uvs: np.ndarray, label: str, max_u: float = 1.0, max_v: float = 1.0) -> None:
    assert np.isfinite(uvs).all(), f"{label}: found NaN or Inf UVs"
    u_min, u_max = float(uvs[:, 0].min()), float(uvs[:, 0].max())
    v_min, v_max = float(uvs[:, 1].min()), float(uvs[:, 1].max())
    assert u_min >= 0.0 and u_max <= max_u, (
        f"{label}: U coordinates out of [0, {max_u}] range (min={u_min}, max={u_max})"
    )
    assert v_min >= 0.0 and v_max <= max_v, (
        f"{label}: V coordinates out of [0, {max_v}] range (min={v_min}, max={v_max})"
    )
    span_u = u_max - u_min
    span_v = v_max - v_min
    assert span_u > 0.1 and span_v > 0.1, (
        f"{label}: degenerate UV span (span_u={span_u:.4f}, span_v={span_v:.4f})"
    )


def _select_only(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def run_tests() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    blender_addon.register()
    try:
        bpy.ops.mesh.primitive_monkey_add()
        obj = bpy.context.active_object
        assert obj is not None and obj.type == "MESH", "Failed to spawn Suzanne"

        mesh = obj.data
        orig_poly_count = len(mesh.polygons)
        orig_quad_count = sum(1 for poly in mesh.polygons if len(poly.vertices) == 4)
        assert orig_quad_count > 0, f"Expected quads on Suzanne, found {orig_quad_count}"

        # 1. Default unwrap in Edit Mode
        bpy.ops.object.mode_set(mode="EDIT")
        result = bpy.ops.uv.autouv_unwrap()
        assert result == {"FINISHED"}, f"Expected {{'FINISHED'}}, got {result}"
        bpy.ops.object.mode_set(mode="OBJECT")

        uvs_default = _extract_uvs(mesh)
        _assert_valid_uvs(uvs_default, "default_unwrap")
        assert len(mesh.polygons) == orig_poly_count
        assert sum(1 for p in mesh.polygons if len(p.vertices) == 4) == orig_quad_count
        settings = bpy.context.scene.autouv_settings
        assert settings.has_stats and settings.last_islands >= 1

        # 2. Fast mode + seams + straighten_strips=False + X-symmetry
        mesh.edges[0].use_seam = True
        bpy.ops.object.mode_set(mode="EDIT")
        result_fast = bpy.ops.uv.autouv_unwrap(
            resolution="2048",
            margin_px=8,
            fast_mode=True,
            respect_seams=True,
            mark_output_seams=True,
            straighten_strips=False,
            symmetry_x=True,
        )
        assert result_fast == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        _assert_valid_uvs(_extract_uvs(mesh), "fast_seams_sym")
        seam_count = sum(1 for edge in mesh.edges if edge.use_seam)
        assert seam_count > 0, "Expected mark_output_seams=True to mark seams"

        # 3. Clear Seams utility
        assert bpy.ops.uv.autouv_clear_seams() == {"FINISHED"}
        assert sum(1 for edge in mesh.edges if edge.use_seam) == 0, "Expected Clear Seams to clear all seams"

        # 4. Selected Faces Only in Edit Mode preserves unselected UVs
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active
        for f in bm.faces:
            f.select = (f.index < 20)
            if not f.select:
                for loop in f.loops:
                    loop[uv_layer].uv = (0.125, 0.875)
        bmesh.update_edit_mesh(mesh)
        assert bpy.ops.uv.autouv_unwrap(selected_only=True, straighten_strips=True) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active
        for f in bm.faces[20:]:
            for loop in f.loops:
                uv = loop[uv_layer].uv
                assert abs(uv.x - 0.125) < 1e-5 and abs(uv.y - 0.875) < 1e-5, (
                    "selected_only=True mutated an unselected face UV"
                )
        bm.free()

        # 5. No existing UV layer (Edit Mode + Object Mode)
        while mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[0])
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.ops.uv.autouv_unwrap() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        _assert_valid_uvs(_extract_uvs(mesh), "no_uv_layer_edit")

        while mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[0])
        assert bpy.ops.uv.autouv_unwrap() == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(mesh), "no_uv_layer_object")

        # 6. 8K margin scaling & straighten_strips on/off on cylinder strip
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=1.0, depth=2.0, end_fill_type="NOTHING")
        cyl = bpy.context.active_object
        assert bpy.ops.uv.autouv_unwrap(resolution="8192", margin_px=64, straighten_strips=True) == {"FINISHED"}
        uv_8k_64 = _extract_uvs(cyl.data)
        _assert_valid_uvs(uv_8k_64, "cyl_8k_64px")
        assert bpy.ops.uv.autouv_unwrap(resolution="1024", margin_px=8, straighten_strips=True) == {"FINISHED"}
        uv_1k_8 = _extract_uvs(cyl.data)
        assert np.allclose(uv_8k_64, uv_1k_8, atol=1e-5), "8K 64px gutter should match 1K 8px gutter on 1024 grid"

        assert bpy.ops.uv.autouv_unwrap(resolution="8192", margin_px=16, straighten_strips=False) == {"FINISHED"}
        uv_no_straight = _extract_uvs(cyl.data)
        _assert_valid_uvs(uv_no_straight, "cyl_8k_no_straighten")

        # 7. Two-tile UDIM packing (FILL_TILES): span [0, 1] and [1, 2] with zero boundary bleed
        bpy.ops.mesh.primitive_cube_add()
        cube_udim = bpy.context.active_object
        assert bpy.ops.uv.autouv_unwrap(
            resolution="4096",
            margin_px=16,
            packing_mode="UDIM",
            udim_tiles=2,
            udim_mode="FILL_TILES",
        ) == {"FINISHED"}
        cube_mesh = cube_udim.data
        cube_uvs = _extract_uvs(cube_mesh)
        _assert_valid_uvs(cube_uvs, "cube_2udim", max_u=2.0, max_v=1.0)
        tile0_faces = 0
        tile1_faces = 0
        uv_act = cube_mesh.uv_layers.active.data
        for poly in cube_mesh.polygons:
            us = [uv_act[li].uv.x for li in poly.loop_indices]
            vs = [uv_act[li].uv.y for li in poly.loop_indices]
            assert all(0.0 < v < 1.0 for v in vs), f"UDIM V bleed on poly {poly.index}: {vs}"
            if all(0.0 < u < 1.0 for u in us):
                tile0_faces += 1
            elif all(1.0 < u < 2.0 for u in us):
                tile1_faces += 1
            else:
                raise AssertionError(f"UDIM tile boundary bleed on poly {poly.index}: {us}")
        assert tile0_faces > 0 and tile1_faces > 0, (
            f"Expected faces in both UDIM tiles 1001 and 1002, got tile0={tile0_faces}, tile1={tile1_faces}"
        )

        # 8. BY_MATERIAL UDIMs & Checker non-destructive toggle restoration
        mat_a = bpy.data.materials.new("Mat_A")
        mat_b = bpy.data.materials.new("Mat_B")
        cube_mesh.materials.append(mat_a)
        cube_mesh.materials.append(mat_b)
        for p in cube_mesh.polygons:
            p.material_index = 0 if p.index < 3 else 1
        assert bpy.ops.uv.autouv_unwrap(packing_mode="UDIM", udim_mode="BY_MATERIAL") == {"FINISHED"}
        assert settings.last_udims_used == 2
        uv_act = cube_mesh.uv_layers.active.data
        for p in cube_mesh.polygons:
            us = [uv_act[li].uv.x for li in p.loop_indices]
            if p.material_index == 0:
                assert all(0.0 <= u <= 1.0 for u in us)
            else:
                assert all(1.0 <= u <= 2.0 for u in us)

        assert bpy.ops.uv.autouv_toggle_checker() == {"FINISHED"}
        assert len(cube_mesh.materials) == 1 and cube_mesh.materials[0].name.startswith("AutoUV_Checker_Mat_")
        assert bpy.ops.uv.autouv_toggle_checker() == {"FINISHED"}
        assert [m.name for m in cube_mesh.materials] == ["Mat_A", "Mat_B"]
        assert [p.material_index for p in cube_mesh.polygons[:4]] == [0, 0, 0, 1]

        # 9. Multi-object BY_OBJECT UDIMs & Apply Scale utility
        cube2 = cube_udim.copy()
        cube2.data = cube_udim.data.copy()
        cube2.scale = (2.0, 0.5, 1.0)
        bpy.context.collection.objects.link(cube2)
        bpy.ops.object.select_all(action="DESELECT")
        cube_udim.select_set(True)
        cube2.select_set(True)
        bpy.context.view_layer.objects.active = cube_udim
        assert bpy.ops.uv.autouv_apply_scale() == {"FINISHED"}
        assert abs(cube2.scale.x - 1.0) < 1e-5 and abs(cube2.scale.y - 1.0) < 1e-5
        assert bpy.ops.uv.autouv_unwrap(packing_mode="UDIM", udim_mode="BY_OBJECT") == {"FINISHED"}
        assert settings.last_udims_used == 2
        assert _extract_uvs(cube2.data)[:, 0].min() >= 1.0

        # 10. Sync UDIM Grid & Select Flipped
        assert bpy.ops.uv.autouv_sync_udim_grid() == {"FINISHED"}
        assert "AutoUV_UDIM_Grid" in bpy.data.images
        _select_only(cube_udim)
        assert bpy.ops.uv.autouv_select_flipped() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert sum(1 for p in cube_udim.data.polygons if p.select) == 0

        # 11. Organic subdivided + displaced icosphere: anti-confetti & target_islands
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(10.0, 0.0, 0.0))
        org = bpy.context.active_object
        bm_org = bmesh.new()
        bm_org.from_mesh(org.data)
        for v in bm_org.verts:
            bump = 0.15 * float(np.sin(3.0 * v.co.x) * np.cos(2.5 * v.co.y) + np.sin(2.0 * v.co.z))
            v.co = v.co * (1.0 + bump)
        bm_org.to_mesh(org.data)
        bm_org.free()
        org.data.update()
        _select_only(org)
        assert bpy.ops.uv.autouv_unwrap(
            min_island_faces=6,
            target_islands=8,
            join_islands=0.45,
            seam_bias="FEWER_SEAMS",
            straighten_strips=False,
        ) == {"FINISHED"}
        org_uvs = _extract_uvs(org.data)
        _assert_valid_uvs(org_uvs, "Organic icosphere")
        assert settings.last_pct_over_1_5x >= 0.0
        assert settings.last_max_stretch >= 1.0

        bm_chk = bmesh.new()
        bm_chk.from_mesh(org.data)
        uv_l = bm_chk.loops.layers.uv.active
        bm_chk.faces.ensure_lookup_table()
        visited = set()
        islands = []
        edge_to_faces = {}
        for f in bm_chk.faces:
            for e in f.edges:
                edge_to_faces.setdefault(e.index, []).append(f)
        for f in bm_chk.faces:
            if f.index in visited:
                continue
            comp = []
            stack = [f]
            visited.add(f.index)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for e in cur.edges:
                    if len(edge_to_faces[e.index]) != 2:
                        continue
                    f_a, f_b = edge_to_faces[e.index]
                    other = f_b if f_a == cur else f_a
                    if other.index in visited:
                        continue
                    va, vb = e.verts
                    uvs_a = {l.vert.index: tuple(l[uv_l].uv) for l in cur.loops if l.vert in (va, vb)}
                    uvs_b = {l.vert.index: tuple(l[uv_l].uv) for l in other.loops if l.vert in (va, vb)}
                    if (
                        abs(uvs_a[va.index][0] - uvs_b[va.index][0]) < 1e-4
                        and abs(uvs_a[va.index][1] - uvs_b[va.index][1]) < 1e-4
                        and abs(uvs_a[vb.index][0] - uvs_b[vb.index][0]) < 1e-4
                        and abs(uvs_a[vb.index][1] - uvs_b[vb.index][1]) < 1e-4
                    ):
                        visited.add(other.index)
                        stack.append(other)
            islands.append(comp)
        bm_chk.free()

        tiny_shards = sum(1 for isl in islands if len(isl) < 4)
        assert tiny_shards == 0, f"Expected 0 sub-4-face shards, got {tiny_shards} (islands={[len(i) for i in islands]})"
        assert len(islands) <= 10, f"Expected <= 10 islands for target_islands=8, got {len(islands)}"

        # 12. Engine operators, preview seams, repack (+Z orient), and overlays
        assert bpy.ops.uv.autouv_preview_seams() == {"FINISHED"}
        assert any(e.use_seam for e in org.data.edges), "autouv_preview_seams should mark viewport seams"
        assert bpy.ops.uv.autouv_unwrap_organic() == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "unwrap_organic")
        assert bpy.ops.uv.autouv_unwrap_smart() == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "unwrap_smart")
        assert bpy.ops.uv.autouv_unwrap_classic() == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "unwrap_classic")

        settings.orient_uvs = True
        assert bpy.ops.uv.autouv_repack() == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "repack with orient_uvs")
        settings.orient_uvs = False

        assert bpy.ops.uv.autouv_toggle_parts() == {"FINISHED"}
        assert "AutoUV_Parts" in org.data.color_attributes
        assert bpy.ops.uv.autouv_toggle_parts() == {"FINISHED"}
        assert "AutoUV_Parts" not in org.data.color_attributes

        assert bpy.ops.uv.autouv_toggle_distortion() == {"FINISHED"}
        assert "AutoUV_Distortion" in org.data.color_attributes
        assert bpy.ops.uv.autouv_toggle_distortion() == {"FINISHED"}
        assert "AutoUV_Distortion" not in org.data.color_attributes

        # Edit mode island operations: split, redo selected island, merge
        bpy.ops.object.mode_set(mode="EDIT")
        bm_ed = bmesh.from_edit_mesh(org.data)
        bm_ed.faces.ensure_lookup_table()
        patch_faces = {bm_ed.faces[0]}
        for _ in range(2):
            patch_faces.update(nf for pf in list(patch_faces) for e in pf.edges for nf in e.link_faces)
        for f in bm_ed.faces:
            f.select = f in patch_faces
        bmesh.update_edit_mesh(org.data, loop_triangles=False, destructive=False)
        assert bpy.ops.uv.autouv_split_selected() == {"FINISHED"}
        assert bpy.ops.uv.autouv_redo_selected_island() == {"FINISHED"}
        bm_ed = bmesh.from_edit_mesh(org.data)
        uv_l_ed = bm_ed.loops.layers.uv.active
        _isls_ed, f2i_ed = island_picker._compute_bm_uv_islands(bm_ed, uv_l_ed)
        sel_isls_ed = {f2i_ed[f.index] for f in bm_ed.faces if f.select}
        if len(sel_isls_ed) < 2:
            for e in bm_ed.edges:
                if len(e.link_faces) == 2 and any(lf.select for lf in e.link_faces):
                    i0, i1 = f2i_ed[e.link_faces[0].index], f2i_ed[e.link_faces[1].index]
                    if i0 != i1:
                        for lf in e.link_faces:
                            lf.select = True
                        break
            bmesh.update_edit_mesh(org.data, loop_triangles=False, destructive=False)
        assert bpy.ops.uv.autouv_merge_islands() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        _assert_valid_uvs(_extract_uvs(org.data), "island ops")

        # 13. Duplicate congruent components with stack_repeats=True
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=2.0, location=(14.0, 0.0, 0.0))
        dup_obj = bpy.context.active_object
        bm_dup = bmesh.new()
        bm_dup.from_mesh(dup_obj.data)
        ret = bmesh.ops.duplicate(bm_dup, geom=list(bm_dup.verts) + list(bm_dup.edges) + list(bm_dup.faces))
        for item in ret["geom"]:
            if isinstance(item, bmesh.types.BMVert):
                item.co.x += 5.0
        bm_dup.to_mesh(dup_obj.data)
        bm_dup.free()
        dup_obj.data.update()
        _select_only(dup_obj)
        assert bpy.ops.uv.autouv_unwrap(
            min_island_faces=1,
            target_islands=0,
            stack_repeats=True,
        ) == {"FINISHED"}
        dup_uvs = _extract_uvs(dup_obj.data)
        _assert_valid_uvs(dup_uvs, "stack_repeats grids")
        n_loops = len(dup_obj.data.loops)
        half = n_loops // 2
        box_a = (
            round(float(dup_uvs[:half, 0].min()), 3),
            round(float(dup_uvs[:half, 0].max()), 3),
            round(float(dup_uvs[:half, 1].min()), 3),
            round(float(dup_uvs[:half, 1].max()), 3),
        )
        box_b = (
            round(float(dup_uvs[half:, 0].min()), 3),
            round(float(dup_uvs[half:, 0].max()), 3),
            round(float(dup_uvs[half:, 1].min()), 3),
            round(float(dup_uvs[half:, 1].max()), 3),
        )
        assert box_a == box_b, f"Expected stacked congruent grids to share UV bounds: {box_a} != {box_b}"

        # 14. Explicit Organic Loop Mode check on displaced icosphere (fresh seams)
        _select_only(org)
        assert bpy.ops.uv.autouv_unwrap(
            organic_mode=True,
            symmetry_x=True,
            respect_seams=False,
            min_island_faces=6,
            target_islands=6,
            join_islands=0.35,
            seam_bias="FEWER_SEAMS",
            straighten_strips=False,
        ) == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "organic_mode icosphere")
        bm_ochk = bmesh.new()
        bm_ochk.from_mesh(org.data)
        uv_lo = bm_ochk.loops.layers.uv.active
        bm_ochk.faces.ensure_lookup_table()
        vis_o = set()
        o_islands = []
        o_e2f = {}
        for f in bm_ochk.faces:
            for e in f.edges:
                o_e2f.setdefault(e.index, []).append(f)
        for f in bm_ochk.faces:
            if f.index in vis_o:
                continue
            comp = []
            st = [f]
            vis_o.add(f.index)
            while st:
                cur = st.pop()
                comp.append(cur)
                for e in cur.edges:
                    if len(o_e2f[e.index]) != 2:
                        continue
                    fa, fb = o_e2f[e.index]
                    other = fb if fa == cur else fa
                    if other.index in vis_o:
                        continue
                    ua = {l.vert.index: tuple(l[uv_lo].uv) for l in cur.loops if l.vert in e.verts}
                    ub = {l.vert.index: tuple(l[uv_lo].uv) for l in other.loops if l.vert in e.verts}
                    if all(
                        abs(ua[v.index][0] - ub[v.index][0]) < 1e-4
                        and abs(ua[v.index][1] - ub[v.index][1]) < 1e-4
                        for v in e.verts
                    ):
                        vis_o.add(other.index)
                        st.append(other)
            o_islands.append(comp)
        bm_ochk.free()
        assert len(o_islands) <= 8, f"Expected <= 8 islands for organic target_islands=6, got {len(o_islands)}"
        o_tiny = sum(1 for isl in o_islands if len(isl) < 4)
        assert o_tiny == 0, f"Expected 0 sub-4-face shards in organic_mode, got {o_tiny}"

        # 15. Viewport Island Picker: join_uv_islands_on_mesh preserves texel density & anchors at largest picked island
        bpy.ops.mesh.primitive_cube_add(location=(22.0, 0.0, 0.0))
        pick_cube = bpy.context.active_object
        pick_mesh = pick_cube.data
        bm_p = bmesh.new()
        bm_p.from_mesh(pick_mesh)
        bm_p.faces.ensure_lookup_table()
        uv_p = bm_p.loops.layers.uv.verify()
        f_large = bm_p.faces[0]
        shared_edge = f_large.edges[0]
        f_small = [f for f in shared_edge.link_faces if f != f_large][0]
        f_large_idx = f_large.index
        f_small_idx = f_small.index
        for e in bm_p.edges:
            e.seam = True
        corners_large = ((0.05, 0.05), (0.30, 0.05), (0.30, 0.30), (0.05, 0.30))
        corners_small = ((0.80, 0.80), (0.90, 0.80), (0.90, 0.90), (0.80, 0.90))
        other_idx = 0
        for f in bm_p.faces:
            if f == f_large:
                cs = corners_large
            elif f == f_small:
                cs = corners_small
            else:
                ox = 0.42 + (other_idx % 2) * 0.14
                oy = 0.05 + (other_idx // 2) * 0.14
                cs = ((ox, oy), (ox + 0.10, oy), (ox + 0.10, oy + 0.10), (ox, oy + 0.10))
                other_idx += 1
            for lp, uv_co in zip(f.loops, cs):
                lp[uv_p].uv = uv_co
        bm_p.to_mesh(pick_mesh)
        bm_p.free()
        pick_mesh.update()

        islands_before_list, _f2i = island_picker.compute_mesh_uv_islands(pick_mesh)
        assert len(islands_before_list) == 6, f"Expected 6 islands before join, got {len(islands_before_list)}"

        join_res = island_picker.join_uv_islands_on_mesh(
            pick_cube, {f_large_idx, f_small_idx}, settings=settings
        )
        assert join_res["islands_before"] == 6
        assert join_res["islands_after"] == 5, (
            f"Expected 5 islands after joining two adjacent faces, got {join_res['islands_after']}"
        )
        assert join_res["shared_seams_cleared"] >= 1
        _assert_valid_uvs(_extract_uvs(pick_mesh), "picker_join_cube")

        bm_chk2 = bmesh.new()
        bm_chk2.from_mesh(pick_mesh)
        bm_chk2.faces.ensure_lookup_table()
        uv_p2 = bm_chk2.loops.layers.uv.active
        fa2 = bm_chk2.faces[f_large_idx]
        fb2 = bm_chk2.faces[f_small_idx]
        common_edges = [e for e in fa2.edges if fb2 in e.link_faces]
        assert len(common_edges) == 1
        ce = common_edges[0]
        assert not ce.seam, "Expected shared edge seam to be cleared after joining islands"
        uva = {l.vert.index: l[uv_p2].uv for l in fa2.loops if l.vert in ce.verts}
        uvb = {l.vert.index: l[uv_p2].uv for l in fb2.loops if l.vert in ce.verts}
        for v in ce.verts:
            assert (uva[v.index] - uvb[v.index]).length < 1e-4, "Shared edge still has a UV split after join"
        merged_pts = [lp[uv_p2].uv for f in (fa2, fb2) for lp in f.loops]
        mu = [p.x for p in merged_pts]
        mv = [p.y for p in merged_pts]
        assert (max(mu) - min(mu)) < 0.55 and (max(mv) - min(mv)) < 0.55, (
            f"Merged island stretched across distant islands: span=({max(mu)-min(mu):.3f}, {max(mv)-min(mv):.3f})"
        )
        bm_chk2.free()

        # 16. Viewport Island Picker: reunwrap_uv_islands_on_mesh in ORGANIC and HARD_SURFACE
        _select_only(org)
        org_picked = set(range(min(24, len(org.data.polygons))))
        re_org = island_picker.reunwrap_uv_islands_on_mesh(org, org_picked, mode="ORGANIC", settings=settings)
        assert re_org["islands_after"] >= 1
        _assert_valid_uvs(_extract_uvs(org.data), "picker_reunwrap_organic")
        re_hs = island_picker.reunwrap_uv_islands_on_mesh(org, org_picked, mode="HARD_SURFACE", settings=settings)
        assert re_hs["islands_after"] >= 1
        _assert_valid_uvs(_extract_uvs(org.data), "picker_reunwrap_hard_surface")

        # 17. Advanced solver settings pass-through & engine_mode syncing
        settings.engine_mode = "ORGANIC"
        assert settings.organic_mode is True and settings.use_quad_loops is True
        settings.engine_mode = "CLASSIC"
        assert settings.organic_mode is False and settings.use_quad_loops is False
        settings.engine_mode = "HARD_SURFACE"
        assert settings.organic_mode is False and settings.use_quad_loops is True

        _select_only(org)
        assert bpy.ops.uv.autouv_unwrap(
            hard_crease_deg=35.0,
            bevel_cap_deg=55.0,
            visibility_weight=1.4,
            quad_loop_turn_penalty=6.5,
            slim_iters=16,
            coaxial_tube_merge=False,
            max_merge_stretch=2.8,
        ) == {"FINISHED"}
        _assert_valid_uvs(_extract_uvs(org.data), "advanced_params")

        # 18. Pick Mode & Edit Mode Split Selected (including tiny 0.04x0.04 island at 4K) + Straighten
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=2.0, location=(28.0, 0.0, 0.0))
        grid_obj = bpy.context.active_object
        grid_mesh = grid_obj.data
        assert bpy.ops.uv.autouv_unwrap(min_island_faces=0, target_islands=1, join_islands=1.0) == {"FINISHED"}
        g_isl_before, _ = island_picker.compute_mesh_uv_islands(grid_mesh)
        assert len(g_isl_before) == 1, f"Expected 1 island before split, got {len(g_isl_before)}"

        split_res = island_picker.split_uv_islands_on_mesh(
            grid_obj, set(range(len(grid_mesh.polygons))), split_count=2, settings=settings
        )
        assert split_res["islands_after"] >= 2, f"Expected >= 2 islands after split, got {split_res['islands_after']}"
        _assert_valid_uvs(_extract_uvs(grid_mesh), "picker_split_2")
        assert any(e.use_seam for e in grid_mesh.edges), "Expected Split Selected to mark cut edges as seams"

        # 18b. Tiny 0.04x0.04 UV island split at 4K / margin_px=4
        settings.resolution = "4096"
        settings.margin_px = 4
        bpy.ops.uv.autouv_unwrap(
            resolution="4096",
            margin_px=4,
            respect_seams=False,
            min_island_faces=0,
            target_islands=1,
            join_islands=1.0,
        )
        bm_tiny = bmesh.new()
        bm_tiny.from_mesh(grid_mesh)
        uv_lt = bm_tiny.loops.layers.uv.active
        for f in bm_tiny.faces:
            for lp in f.loops:
                lp[uv_lt].uv = (0.10 + lp[uv_lt].uv.x * 0.04, 0.10 + lp[uv_lt].uv.y * 0.04)
        bm_tiny.to_mesh(grid_mesh)
        bm_tiny.free()
        grid_mesh.update()
        assert len(island_picker.compute_mesh_uv_islands(grid_mesh)[0]) == 1
        split_tiny = island_picker.split_uv_islands_on_mesh(
            grid_obj, set(range(len(grid_mesh.polygons))), split_count=2, settings=settings
        )
        assert split_tiny["islands_after"] >= 2, f"Tiny island split failed: {split_tiny}"
        tiny_uvs = _extract_uvs(grid_mesh)
        assert np.isfinite(tiny_uvs).all() and tiny_uvs.min() >= 0.0 and tiny_uvs.max() <= 1.0
        settings.resolution = "1024"

        # 18c. Edit Mode uv.autouv_split_selected on whole 1-island selection AND partial-island selection
        assert bpy.ops.uv.autouv_unwrap(respect_seams=False, min_island_faces=0, target_islands=1, join_islands=1.0) == {"FINISHED"}
        assert len(island_picker.compute_mesh_uv_islands(grid_mesh)[0]) == 1
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        assert bpy.ops.uv.autouv_split_selected() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(island_picker.compute_mesh_uv_islands(grid_mesh)[0]) >= 2, "Edit Mode whole-island split failed"

        assert bpy.ops.uv.autouv_unwrap(respect_seams=False, min_island_faces=0, target_islands=1, join_islands=1.0) == {"FINISHED"}
        bpy.ops.object.mode_set(mode="EDIT")
        bm_part = bmesh.from_edit_mesh(grid_mesh)
        bm_part.faces.ensure_lookup_table()
        for f in bm_part.faces:
            f.select = (f.index < 4)
        bmesh.update_edit_mesh(grid_mesh)
        assert bpy.ops.uv.autouv_split_selected() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(island_picker.compute_mesh_uv_islands(grid_mesh)[0]) >= 2, "Edit Mode partial-island split failed"

        # Straighten Selected on cylinder strip
        _select_only(cyl)
        assert bpy.ops.uv.autouv_unwrap(straighten_strips=False) == {"FINISHED"}
        cyl_faces_all = set(range(len(cyl.data.polygons)))
        str_res = island_picker.straighten_uv_islands_on_mesh(cyl, cyl_faces_all, settings=settings)
        assert str_res["islands_after"] >= 1
        _assert_valid_uvs(_extract_uvs(cyl.data), "picker_straighten_cyl")

        # 19. 3D UV Sculpt Brushes (Grab, Relax, Gentle Pinch, Expand + Pin Borders + Anchored Adjust)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5, size=2.0, location=(34.0, 0.0, 0.0))
        sculpt_obj = bpy.context.active_object
        sculpt_mesh = sculpt_obj.data
        assert bpy.ops.uv.autouv_unwrap(min_island_faces=0, target_islands=1) == {"FINISHED"}

        g_sculpt = uv_viewport_edit.build_uv_node_graph(sculpt_mesh)
        border_indices = np.nonzero(g_sculpt.is_border_np)[0]
        interior_indices = np.nonzero(~g_sculpt.is_border_np)[0]
        assert len(border_indices) > 0 and len(interior_indices) > 0
        border_uvs_before = g_sculpt.uvs_np[border_indices].copy()
        interior_uvs_before = g_sculpt.uvs_np[interior_indices].copy()

        center_poly = min(
            range(len(sculpt_mesh.polygons)),
            key=lambda i: sculpt_mesh.polygons[i].center.length,
        )
        hit_p = np.array(tuple(sculpt_mesh.polygons[center_poly].center), dtype=np.float32)
        hit_n = np.array((0.0, 0.0, 1.0), dtype=np.float32)
        hit_uv = uv_viewport_edit._hit_poly_barycentric_uv(g_sculpt, center_poly, hit_p)

        n_grab = uv_viewport_edit.apply_uv_grab_stroke(
            sculpt_mesh,
            hit_p,
            hit_n,
            center_poly,
            np.array((0.15, 0.08, 0.0), dtype=np.float32),
            radius_3d=0.9,
            strength=0.8,
            pin_borders=True,
            graph=g_sculpt,
        )
        assert n_grab > 0
        assert np.allclose(g_sculpt.uvs_np[border_indices], border_uvs_before, atol=1e-6), "Border nodes moved despite pin_borders=True"
        assert np.max(np.abs(g_sculpt.uvs_np[interior_indices] - interior_uvs_before)) > 1e-3, "Grab brush did not move interior UVs"

        uvs_pre_relax = g_sculpt.uvs_np[interior_indices].copy()
        n_relax = uv_viewport_edit.apply_uv_relax_stroke(
            sculpt_mesh, hit_p, center_poly, radius_3d=0.9, strength=0.7, pin_borders=True, iterations=3, graph=g_sculpt
        )
        assert n_relax > 0 and np.isfinite(g_sculpt.uvs_np).all()
        assert np.max(np.abs(g_sculpt.uvs_np[interior_indices] - uvs_pre_relax)) > 1e-4, "Relax brush had no effect"

        # Gentle Pinch at strength=0.16 visually pinches inward (pushes UVs away from hit_uv cleanly < 0.02 per dab)
        uvs_pre_pinch = g_sculpt.uvs_np[interior_indices].copy()
        d_pre_pinch = np.mean(np.linalg.norm(uvs_pre_pinch - hit_uv[None, :], axis=1))
        n_pinch = uv_viewport_edit.apply_uv_pinch_stroke(
            sculpt_mesh, hit_p, center_poly, radius_3d=0.9, strength=0.16, pin_borders=True, invert=False, graph=g_sculpt
        )
        d_post_pinch = np.mean(np.linalg.norm(g_sculpt.uvs_np[interior_indices] - hit_uv[None, :], axis=1))
        max_pinch_step = float(np.max(np.linalg.norm(g_sculpt.uvs_np[interior_indices] - uvs_pre_pinch, axis=1)))
        assert n_pinch > 0 and d_post_pinch > d_pre_pinch, "Pinch brush should push UVs outward from hit_uv (pinch texture inward)"
        assert 0.0 < max_pinch_step < 0.02, f"Expected gentle pinch step < 0.02 at 0.16 strength, got {max_pinch_step}"

        # Expand brush visually expands outward (pulls interior UVs toward hit_uv gently)
        d_pre_expand = d_post_pinch
        n_expand = uv_viewport_edit.apply_uv_expand_stroke(
            sculpt_mesh, hit_p, center_poly, radius_3d=0.9, strength=0.30, pin_borders=True, graph=g_sculpt
        )
        d_post_expand = np.mean(np.linalg.norm(g_sculpt.uvs_np[interior_indices] - hit_uv[None, :], axis=1))
        assert n_expand > 0 and d_post_expand < d_pre_expand, "Expand brush should pull UVs inward toward hit_uv (expand texture outward)"
        assert np.allclose(g_sculpt.uvs_np[border_indices], border_uvs_before, atol=1e-6), "Pinch/Expand moved pinned borders"
        assert np.isfinite(_extract_uvs(sculpt_mesh)).all()

        # Cached cumulative Grab brush directly in Edit Mode via bmesh.from_edit_mesh
        bpy.ops.object.mode_set(mode="EDIT")
        bm_gr = bmesh.from_edit_mesh(sculpt_mesh)
        uv_l_gr = bm_gr.loops.layers.uv.active
        g_edit, _ = uv_viewport_edit.build_bmesh_uv_graph(bm_gr, uv_l_gr)
        int_edit = np.nonzero(~g_edit.is_border_np)[0]
        grab_cache = uv_viewport_edit.prepare_uv_grab_cache(
            g_edit, hit_p, center_poly, radius_3d=0.9, strength=0.8, pin_borders=True
        )
        assert grab_cache is not None
        uvs_before_cache = g_edit.uvs_np[int_edit].copy()
        n_cached = uv_viewport_edit.apply_uv_grab_from_cache(
            sculpt_obj, g_edit, grab_cache, np.array((0.10, 0.05, 0.0), dtype=np.float32), commit=True
        )
        assert n_cached > 0
        assert np.max(np.abs(g_edit.uvs_np[int_edit] - uvs_before_cache)) > 1e-4
        # Moving back to zero cumulative delta restores exact initial UVs
        uv_viewport_edit.apply_uv_grab_from_cache(
            sculpt_obj, g_edit, grab_cache, np.array((0.0, 0.0, 0.0), dtype=np.float32), commit=True
        )
        assert np.allclose(g_edit.uvs_np[int_edit], uvs_before_cache, atol=1e-6)
        bpy.ops.object.mode_set(mode="OBJECT")

        # Smooth delta F / Shift+F adjust math (never jumps on key press)
        assert abs(uv_viewport_edit.compute_anchored_brush_adjust("RADIUS", (500.0, 400.0), (500.0, 400.0), 75.0) - 75.0) < 1e-4
        assert abs(uv_viewport_edit.compute_anchored_brush_adjust("RADIUS", (500.0, 400.0), (545.0, 400.0), 75.0) - 120.0) < 1e-4
        assert abs(uv_viewport_edit.compute_anchored_brush_adjust("STRENGTH", (500.0, 400.0), (500.0, 400.0), 0.35) - 0.35) < 1e-4
        assert abs(uv_viewport_edit.compute_anchored_brush_adjust("STRENGTH", (500.0, 400.0), (550.0, 400.0), 0.35) - 0.50) < 1e-4

        # 20. 3D UV Edit Mode forces Edit Mode, installs G/R/S keymaps, provides Gizmo frame & proportional transform
        _select_only(sculpt_obj)
        assert sculpt_obj.mode == "OBJECT"
        assert bpy.ops.uv.autouv_toggle_uv_edit() == {"FINISHED"}
        assert uv_viewport_edit.is_uv_edit_active()
        assert sculpt_obj.mode == "EDIT", f"Expected Enter 3D UV Edit to switch to EDIT mode, got {sculpt_obj.mode}"
        assert not checker.is_checker_active(bpy.context), (
            "UV Checker must stay OFF by default when entering 3D UV Edit Mode"
        )
        assert bpy.ops.uv.autouv_toggle_checker() == {"FINISHED"}
        assert checker.is_checker_active(bpy.context)
        assert bpy.ops.uv.autouv_toggle_checker() == {"FINISHED"}
        assert not checker.is_checker_active(bpy.context)
        assert "bl_rna" in uv_viewport_edit.VIEW3D_GGT_autouv_transform.__dict__, (
            "3D UV Transform GizmoGroup not registered"
        )
        if bpy.context.window_manager.keyconfigs.addon is not None:
            assert uv_viewport_edit.get_active_uv_keymap_count() >= 6, "Expected G/R/S keymap overrides active"

        bm_tr = bmesh.from_edit_mesh(sculpt_mesh)
        bm_tr.verts.ensure_lookup_table()
        uv_l_tr = bm_tr.loops.layers.uv.active
        for f in bm_tr.faces:
            f.select = False
        for e in bm_tr.edges:
            e.select = False
        for v in bm_tr.verts:
            v.select = False
        center_v = min(bm_tr.verts, key=lambda v: v.co.length)
        center_v.select = True
        bm_tr.select_flush(True)
        bmesh.update_edit_mesh(sculpt_mesh)

        frame = uv_viewport_edit.compute_selection_tangent_frame(sculpt_obj)
        assert frame is not None, "Expected valid selection tangent frame for gizmo placement"
        _cen, t_ax, b_ax, n_ax = frame
        assert abs(t_ax.length - 1.0) < 1e-4 and abs(b_ax.length - 1.0) < 1e-4 and abs(n_ax.length - 1.0) < 1e-4
        assert abs(t_ax.dot(n_ax)) < 1e-4 and abs(b_ax.dot(n_ax)) < 1e-4

        basis = uv_viewport_edit.compute_selection_uv_basis(sculpt_obj)
        assert basis is not None
        du_test, dv_test = uv_viewport_edit.compute_uv_translate_delta(
            basis["tu_tan"] * 0.25, basis, axis_lock="U"
        )
        assert abs(du_test + 0.25) < 1e-4 and abs(dv_test) < 1e-6, (
            f"Expected dragging along +T_u to yield (-0.25, 0.0), got ({du_test}, {dv_test})"
        )
        du_v, dv_v = uv_viewport_edit.compute_uv_translate_delta(
            basis["tv_tan"] * 0.25, basis, axis_lock="V"
        )
        assert abs(du_v) < 1e-6 and abs(dv_v + 0.25) < 1e-4, (
            f"Expected dragging along +T_v to yield (0.0, -0.25), got ({du_v}, {dv_v})"
        )
        assert uv_viewport_edit.compute_uv_rotate_angle(-0.4, handedness=1.0, view_sign=1.0) > 0.0
        for tool_id in ("TRANSLATE", "ROTATE", "SCALE"):
            settings.uv_transform_tool = tool_id
            assert settings.uv_transform_tool == tool_id

        graph_tr, nodes_tr = uv_viewport_edit.build_bmesh_uv_graph(bm_tr, uv_l_tr)
        seeds_tr, _ = uv_viewport_edit._selected_seed_nodes(bm_tr, graph_tr)
        assert len(seeds_tr) >= 1
        orig_tr = [(float(lp[uv_l_tr].uv.x), float(lp[uv_l_tr].uv.y)) for f in bm_tr.faces for lp in f.loops]
        for falloff_name in ("SMOOTH", "SPHERE", "LINEAR", "SHARP"):
            weights_tr = uv_viewport_edit.compute_proportional_weights(nodes_tr, seeds_tr, prop_size=1.2, falloff=falloff_name)
            assert len(weights_tr) > len(seeds_tr), f"Expected proportional weights beyond seed verts for {falloff_name}"
            cnt = uv_viewport_edit.apply_uv_transform_bmesh(
                bm_tr, uv_l_tr, orig_tr, weights_tr, nodes_tr, (0.5, 0.5),
                mode="TRANSLATE", delta_uv=(0.05, -0.03),
            )
            assert cnt > 0
            cnt_r = uv_viewport_edit.apply_uv_transform_bmesh(
                bm_tr, uv_l_tr, orig_tr, weights_tr, nodes_tr, (0.5, 0.5),
                mode="ROTATE", angle_rad=0.25,
            )
            cnt_s = uv_viewport_edit.apply_uv_transform_bmesh(
                bm_tr, uv_l_tr, orig_tr, weights_tr, nodes_tr, (0.5, 0.5),
                mode="SCALE", scale_factor=1.15,
            )
            assert cnt_r > 0 and cnt_s > 0
        bmesh.update_edit_mesh(sculpt_mesh)

        # Exiting 3D UV Edit restores OBJECT mode, clears keymaps, and restores materials
        assert bpy.ops.uv.autouv_toggle_uv_edit() == {"FINISHED"}
        assert not uv_viewport_edit.is_uv_edit_active()
        assert sculpt_obj.mode == "OBJECT", f"Expected Exit 3D UV Edit to restore OBJECT mode, got {sculpt_obj.mode}"
        assert uv_viewport_edit.get_active_uv_keymap_count() == 0, "Expected keymap overrides cleaned up on exit"
        assert not checker.is_checker_active(bpy.context)
        assert np.isfinite(_extract_uvs(sculpt_mesh)).all()

        # 21. Checker helper set_checker_active ON/OFF
        _select_only(sculpt_obj)
        ok_on, _ = checker.set_checker_active(bpy.context, True, resolution=512)
        assert ok_on and checker.is_checker_active(bpy.context)
        ok_off, _ = checker.set_checker_active(bpy.context, False)
        assert ok_off and not checker.is_checker_active(bpy.context)

        # 22. Standalone Edit Mode Merge Islands (Face Select, Edge Select, and 1-island guard)
        bpy.ops.mesh.primitive_cube_add(location=(42.0, 0.0, 0.0))
        m_cube = bpy.context.active_object
        m_mesh = m_cube.data
        bm_m = bmesh.new()
        bm_m.from_mesh(m_mesh)
        bm_m.faces.ensure_lookup_table()
        bm_m.edges.ensure_lookup_table()
        uv_m = bm_m.loops.layers.uv.verify()
        for e in bm_m.edges:
            e.seam = True
        for idx_f, f in enumerate(bm_m.faces):
            ox = 0.05 + (idx_f % 3) * 0.25
            oy = 0.05 + (idx_f // 3) * 0.25
            for lp, uv_co in zip(f.loops, ((ox, oy), (ox + 0.16, oy), (ox + 0.16, oy + 0.16), (ox, oy + 0.16))):
                lp[uv_m].uv = uv_co
        bm_m.to_mesh(m_mesh)
        bm_m.free()
        m_mesh.update()
        _select_only(m_cube)

        # 22a. Selecting only 1 island must return CANCELLED cleanly
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bm_me = bmesh.from_edit_mesh(m_mesh)
        bm_me.faces.ensure_lookup_table()
        bm_me.edges.ensure_lookup_table()
        f0_m = bm_me.faces[0]
        f0_m.select = True
        bmesh.update_edit_mesh(m_mesh)
        assert bpy.ops.uv.autouv_merge_islands() == {"CANCELLED"}

        # 22b. Face Select across 2 adjacent islands -> merges 6 -> 5 and clears shared seam
        shared_e0 = f0_m.edges[0]
        f1_m = [f for f in shared_e0.link_faces if f != f0_m][0]
        f1_m.select = True
        bmesh.update_edit_mesh(m_mesh)
        assert bpy.ops.uv.autouv_merge_islands() == {"FINISHED"}
        assert not shared_e0.seam, "Expected Face Select Merge Islands to clear shared seam"
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(island_picker.compute_mesh_uv_islands(m_mesh)[0]) == 5

        # 22c. Edge Select on shared seam edge between 2 remaining islands -> merges 5 -> 4
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="EDGE")
        bpy.ops.mesh.select_all(action="DESELECT")
        bm_me2 = bmesh.from_edit_mesh(m_mesh)
        bm_me2.edges.ensure_lookup_table()
        uv_me2 = bm_me2.loops.layers.uv.active
        _isls2, f2i2 = island_picker._compute_bm_uv_islands(bm_me2, uv_me2)
        target_e = next(
            e for e in bm_me2.edges
            if len(e.link_faces) == 2 and f2i2[e.link_faces[0].index] != f2i2[e.link_faces[1].index]
        )
        target_e.select = True
        bmesh.update_edit_mesh(m_mesh)
        assert bpy.ops.uv.autouv_merge_islands() == {"FINISHED"}
        assert not target_e.seam, "Expected Edge Select Merge Islands to clear selected seam edge"
        bpy.ops.object.mode_set(mode="OBJECT")
        assert len(island_picker.compute_mesh_uv_islands(m_mesh)[0]) == 4
        _assert_valid_uvs(_extract_uvs(m_mesh), "standalone_merge_islands")

        # 23. Pick Islands: Graph coloring, Edit-Mode color guard, and Box/Lasso selection helpers
        bm_gc = bmesh.new()
        bm_gc.from_mesh(pick_mesh)
        bm_gc.edges.ensure_lookup_table()
        bm_gc.faces.ensure_lookup_table()
        isls_gc, f2i_gc = island_picker.compute_mesh_uv_islands(pick_mesh)
        g_cols = island_picker.assign_island_graph_colors(bm_gc, isls_gc, f2i_gc)
        assert len(g_cols) == len(isls_gc)
        for e in bm_gc.edges:
            if len(e.link_faces) == 2:
                i0 = f2i_gc[e.link_faces[0].index]
                i1 = f2i_gc[e.link_faces[1].index]
                if i0 != i1:
                    assert g_cols[i0] != g_cols[i1], "Adjacent islands should never share a graph color"
        bm_gc.free()

        # Calling _refresh_picker_colors_and_outlines in EDIT mode must NOT raise RuntimeError
        bpy.ops.object.mode_set(mode="EDIT")
        dummy_sess = island_picker._PickerSession(
            obj_name=m_cube.name, islands=[[0]], face_to_island={0: 0}
        )
        island_picker._refresh_picker_colors_and_outlines(dummy_sess, m_cube)
        bpy.ops.object.mode_set(mode="OBJECT")

        assert island_picker.point_in_box((50.0, 50.0), (10.0, 10.0), (100.0, 100.0))
        assert not island_picker.point_in_box((5.0, 50.0), (10.0, 10.0), (100.0, 100.0))
        tri_poly = [(0.0, 0.0), (100.0, 0.0), (50.0, 100.0)]
        assert island_picker.point_in_polygon_2d((50.0, 30.0), tri_poly)
        assert not island_picker.point_in_polygon_2d((5.0, 80.0), tri_poly)
        assert island_picker.apply_island_region_selection({0, 1}, {1, 2}, shift=False, alt=False) == {1, 2}
        assert island_picker.apply_island_region_selection({0, 1}, {1, 2}, shift=True, alt=False) == {0, 1, 2}
        assert island_picker.apply_island_region_selection({0, 1, 2}, {1}, shift=False, alt=True) == {0, 2}
        assert island_picker.apply_island_region_selection({0, 1, 2}, {1, 2}, shift=False, subtract=True) == {0}

        # 24. Respect Seams OFF default, engine<->preset sync, CUSTOM auto-switch & JSON Save/Delete presets
        with tempfile.TemporaryDirectory() as tmpdir:
            properties._PRESETS_PATH_OVERRIDE = Path(tmpdir) / "presets.json"
            try:
                settings = bpy.context.scene.autouv_settings
                assert not settings.respect_seams, "respect_seams must default to False"
                for pid in ("ORGANIC", "HARD_SURFACE", "CLASSIC", "GAME_FAST", "VFX_UDIM"):
                    properties.apply_preset_values(settings, pid)
                    assert not settings.respect_seams, f"Preset {pid} must set respect_seams=False"
                settings.engine_mode = "ORGANIC"
                assert settings.preset == "ORGANIC"
                assert settings.organic_mode is True
                settings.engine_mode = "CLASSIC"
                assert settings.preset == "CLASSIC"
                assert settings.use_quad_loops is False
                settings.engine_mode = "HARD_SURFACE"
                assert settings.preset == "HARD_SURFACE"
                assert settings.use_quad_loops is True

                # Manual change must flip preset to CUSTOM without mutating values
                settings.margin_px = 14
                assert settings.preset == "CUSTOM", f"Expected CUSTOM on edit, got {settings.preset}"
                assert settings.margin_px == 14

                assert bpy.ops.uv.autouv_save_preset(preset_name="StudioTest") == {"FINISHED"}
                assert settings.preset == "USER:StudioTest"
                settings.margin_px = 20
                assert settings.preset == "CUSTOM"
                settings.preset = "USER:StudioTest"
                assert settings.margin_px == 14
                assert bpy.ops.uv.autouv_delete_preset() == {"FINISHED"}
                assert settings.preset == "HARD_SURFACE"
                assert "StudioTest" not in properties.load_user_presets()
            finally:
                properties._PRESETS_PATH_OVERRIDE = None

        # 25. Pick Islands Blender-style click replace/clear/Shift, Circle & Hide/Reveal helpers
        assert island_picker.point_in_circle((103.0, 104.0), (100.0, 100.0), 5.0)
        assert not island_picker.point_in_circle((106.0, 100.0), (100.0, 100.0), 5.0)
        assert island_picker.apply_click_selection({0, 1}, 2, shift=False) == {2}
        assert island_picker.apply_click_selection({0, 1}, -1, shift=False) == set()
        assert island_picker.apply_click_selection({0, 1}, -1, shift=True) == {0, 1}
        assert island_picker.apply_click_selection({0, 1}, 1, shift=True) == {0}
        assert island_picker.apply_click_selection({0, 1}, 2, shift=True) == {0, 1, 2}

        p_after, h_after = island_picker.apply_hide_action({1}, 4, set(), "HIDE_SELECTED")
        assert p_after == set() and h_after == {1}
        p_unsel, h_unsel = island_picker.apply_hide_action({2}, 4, {1}, "HIDE_UNSELECTED")
        assert p_unsel == {2} and h_unsel == {0, 1, 3}
        p_rev, h_rev = island_picker.apply_hide_action(p_unsel, 4, h_unsel, "REVEAL")
        assert p_rev == {2} and h_rev == set()

        # 26. Balanced quad splitting (50/50 and 25/75) + 2-Point Loop Cut
        grid_mesh = bpy.data.meshes.new("AutoUV_TestGridMesh")
        bm_g = bmesh.new()
        bmesh.ops.create_grid(bm_g, x_segments=8, y_segments=4, size=1.0)
        for v in bm_g.verts:
            v.co.x *= 2.0
        bm_g.to_mesh(grid_mesh)
        bm_g.free()
        grid_obj = bpy.data.objects.new("AutoUV_TestGrid", grid_mesh)
        bpy.context.collection.objects.link(grid_obj)
        assert len(grid_mesh.polygons) == 32, f"Expected 32 quads, got {len(grid_mesh.polygons)}"
        _select_only(grid_obj)
        properties.apply_preset_values(bpy.context.scene.autouv_settings, "HARD_SURFACE")
        bpy.context.scene.autouv_settings.split_balance = 0.85
        bpy.context.scene.autouv_settings.split_ratio = 0.50
        bpy.context.scene.autouv_settings.split_direction = "AUTO_LONGEST"
        bpy.ops.uv.autouv_unwrap(respect_seams=False, target_islands=1, min_island_faces=0, join_islands=1.0)
        isls_g0, _ = island_picker.compute_mesh_uv_islands(grid_mesh)
        assert len(isls_g0) == 1, f"Expected 1 starting grid island, got {len(isls_g0)}"

        sp_half = island_picker.split_uv_islands_on_mesh(
            grid_obj, set(range(32)), split_count=2, settings=bpy.context.scene.autouv_settings
        )
        assert sp_half["islands_after"] == 2, f"Expected 50/50 split -> 2 islands, got {sp_half}"
        isls_half, _ = island_picker.compute_mesh_uv_islands(grid_mesh)
        counts_half = sorted(len(x) for x in isls_half)
        assert abs(counts_half[0] - counts_half[1]) <= 4, f"Expected near-equal quad counts, got {counts_half}"

        # Reset grid to 1 island and split with 25/75 ratio
        bpy.ops.uv.autouv_unwrap(respect_seams=False, target_islands=1, min_island_faces=0, join_islands=1.0)
        bpy.context.scene.autouv_settings.split_ratio = 0.25
        sp_quarter = island_picker.split_uv_islands_on_mesh(
            grid_obj, set(range(32)), split_count=2, settings=bpy.context.scene.autouv_settings
        )
        assert sp_quarter["islands_after"] == 2
        isls_q, _ = island_picker.compute_mesh_uv_islands(grid_mesh)
        counts_q = sorted(len(x) for x in isls_q)
        assert counts_q[0] / 32.0 <= 0.35, f"Expected skewed ~25% split, got {counts_q}"

        # Reset grid to 1 island and run 2-Point Loop Cut across middle seam loop
        bpy.ops.uv.autouv_unwrap(respect_seams=False, target_islands=1, min_island_faces=0, join_islands=1.0)
        bm_tpc = bmesh.new()
        bm_tpc.from_mesh(grid_mesh)
        bm_tpc.verts.ensure_lookup_table()
        # Pick two opposite-edge boundary verts nearest x=0
        top_v = min((v for v in bm_tpc.verts if v.co.y > 0.9), key=lambda v: abs(v.co.x))
        bot_v = min((v for v in bm_tpc.verts if v.co.y < -0.9), key=lambda v: abs(v.co.x))
        v1_i, v2_i = top_v.index, bot_v.index
        bm_tpc.free()
        tpc_res = island_picker.apply_two_point_loop_cut(grid_obj, v1_i, v2_i, settings=bpy.context.scene.autouv_settings)
        assert tpc_res["path_edges"] == 4, f"Expected straight 4-edge loop cut on 8x4 grid, got {tpc_res}"
        assert tpc_res["islands_after"] >= 2, f"Expected 2-Point Loop Cut to create >= 2 islands, got {tpc_res}"

        # 27. Pre-Unwrap Seam Painting: Protect (-1.0) repels seams, Attract (+1.0) pulls seams
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1.0, depth=2.0, end_fill_type="NOTHING")
        cyl_obj = bpy.context.active_object
        cyl_mesh = cyl_obj.data
        _select_only(cyl_obj)
        # Protect x >= -0.5 wall, Attract meridian at (-1.0, 0.0, +/-1.0)
        for _ in range(4):
            seam_paint.apply_seam_paint_dab(cyl_obj, (1.0, 0.0, 0.0), radius_3d=2.05, brush_mode="PROTECT", strength=1.0)
            seam_paint.apply_seam_paint_dab(cyl_obj, (-1.0, 0.0, 1.0), radius_3d=0.45, brush_mode="ATTRACT", strength=1.0)
            seam_paint.apply_seam_paint_dab(cyl_obj, (-1.0, 0.0, -1.0), radius_3d=0.45, brush_mode="ATTRACT", strength=1.0)
        w_check = seam_paint.get_vertex_seam_weights(cyl_mesh)
        assert float(w_check.min()) < -0.5 and float(w_check.max()) > 0.5
        properties.apply_preset_values(bpy.context.scene.autouv_settings, "HARD_SURFACE")
        bpy.ops.uv.autouv_unwrap(respect_seams=False, mark_output_seams=True, min_island_faces=0)
        bm_sp = bmesh.new()
        bm_sp.from_mesh(cyl_mesh)
        bm_sp.edges.ensure_lookup_table()
        bm_sp.verts.ensure_lookup_table()
        seam_weights = [
            0.5 * (float(w_check[e.verts[0].index]) + float(w_check[e.verts[1].index]))
            for e in bm_sp.edges
            if e.seam
        ]
        bm_sp.free()
        assert len(seam_weights) >= 1, "Open cylinder unwrap must place at least 1 longitudinal seam"
        assert all(sw >= -0.25 for sw in seam_weights), f"Seam violated protected red region: {seam_weights}"
        assert any(sw > 0.25 for sw in seam_weights), f"Expected seam attracted to green region: {seam_weights}"

        # 28. Hard-Surface Part Segmentation updates across crease angles & guides unwrap
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        hs_obj = bpy.context.active_object
        hs_mesh = hs_obj.data
        _select_only(hs_obj)
        bm_hs = bmesh.new()
        bm_hs.from_mesh(hs_mesh)
        bmesh.ops.bevel(bm_hs, geom=list(bm_hs.edges), offset=0.15, segments=1, affect="EDGES")
        bm_hs.to_mesh(hs_mesh)
        bm_hs.free()
        hs_mesh.update()

        bpy.context.scene.autouv_settings.hard_crease_deg = 25.0
        bpy.context.scene.autouv_settings.bevel_cap_deg = 30.0
        assert bpy.ops.uv.autouv_segment_hard_surface() == {"FINISHED"}
        assert overlays.is_hs_parts_active(bpy.context)
        p_attr_25 = hs_mesh.attributes.get(overlays._HS_PART_FACE_ATTR)
        assert p_attr_25 is not None
        vals_25 = np.empty(len(hs_mesh.polygons), dtype=np.int32)
        p_attr_25.data.foreach_get("value", vals_25)
        parts_25 = len(set(vals_25.tolist()))
        assert parts_25 >= 2, f"Expected >= 2 hard-surface parts at 25 deg, got {parts_25}"

        bpy.context.scene.autouv_settings.hard_crease_deg = 85.0
        bpy.context.scene.autouv_settings.bevel_cap_deg = 90.0
        assert bpy.ops.uv.autouv_segment_hard_surface() == {"FINISHED"}
        vals_85 = np.empty(len(hs_mesh.polygons), dtype=np.int32)
        hs_mesh.attributes.get(overlays._HS_PART_FACE_ATTR).data.foreach_get("value", vals_85)
        parts_85 = len(set(vals_85.tolist()))
        assert parts_85 <= parts_25, f"Higher crease threshold should not produce more parts ({parts_25} -> {parts_85})"

        assert bpy.ops.uv.autouv_unwrap(respect_seams=False) == {"FINISHED"}
        assert bpy.ops.uv.autouv_clear_hs_parts() == {"FINISHED"}
        assert not overlays.is_hs_parts_active(bpy.context)

        print(
            f"PASS: Full AutoUV addon & solver suite verified "
            f"(Suzanne quads={orig_quad_count}/{orig_poly_count}, 8K parity=ok, "
            f"2-UDIM tile0={tile0_faces}/tile1={tile1_faces}, BY_MATERIAL=ok, BY_OBJECT=ok, checker=ok, "
            f"org_islands={len(islands)}, org_loop_mode={len(o_islands)}, overlays=ok, stack_repeats=ok, "
            f"picker_join=6->{join_res['islands_after']}, picker_split={split_res['islands_after']}, "
            f"tiny_split={split_tiny['islands_after']}, sculpt_grab_relax_pinch_expand=ok, "
            f"prop_transform_gizmo=ok, merge_edit_mode=6->5->4, graph_colors=ok, box_lasso=ok, "
            f"presets_sync_custom_json=ok, balanced_split={counts_half}, quarter_split={counts_q}, "
            f"tpc_cut={tpc_res['islands_after']}, seam_paint=ok, hs_parts={parts_25}->{parts_85})"
        )
    finally:
        blender_addon.unregister()


if __name__ == "__main__":
    run_tests()
