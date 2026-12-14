from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import blender_addon
import eval_test_model as etm

TARGET_OBJECTS = ["monster", "male"]
OUT_DIR = TESTS_DIR / "out"


def _compute_quad_loop_and_sym_metrics(
    obj: bpy.types.Object, uv_layer_name: str
) -> tuple[float, int, int, float]:
    """Return (quad_loop_align_pct, v4_straight, v4_total, x_sym_seam_pct)."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.get(uv_layer_name)
        if uv_layer is None:
            return 0.0, 0, 0, 0.0

        seam_edges: set[int] = set()
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces[0], e.link_faces[1]
            ua = {l.vert: l[uv_layer].uv for l in f0.loops if l.vert in e.verts}
            ub = {l.vert: l[uv_layer].uv for l in f1.loops if l.vert in e.verts}
            if any((ua[v] - ub[v]).length > 1e-4 for v in e.verts):
                seam_edges.add(e.index)

        v4_straight = 0
        v4_total = 0
        for v in bm.verts:
            if len(v.link_edges) != 4 or not v.link_faces:
                continue
            if not all(len(f.verts) == 4 for f in v.link_faces):
                continue
            inc_seams = [e for e in v.link_edges if e.index in seam_edges]
            if len(inc_seams) == 2:
                v4_total += 1
                if set(inc_seams[0].link_faces).isdisjoint(set(inc_seams[1].link_faces)):
                    v4_straight += 1

        quad_loop_pct = (100.0 * v4_straight / v4_total) if v4_total > 0 else 100.0

        # Bilateral X-symmetry of interior UV seams in object local space (after bbox center shift)
        xs = [float(v.co.x) for v in bm.verts]
        ys = [float(v.co.y) for v in bm.verts]
        zs = [float(v.co.z) for v in bm.verts]
        cx = 0.5 * (min(xs) + max(xs))
        diag = float(np.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2))
        edge_lens = sorted(e.calc_length() for e in bm.edges if e.calc_length() > 1e-10)
        med_el = edge_lens[len(edge_lens) // 2] if edge_lens else 1e-3
        tol = max(0.012 * diag, 0.5 * med_el)
        quant = max(tol * 0.5, 1e-5)

        buckets: dict[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
        seam_ends: list[tuple[np.ndarray, np.ndarray]] = []
        for eid in seam_edges:
            e = bm.edges[eid]
            pa = np.array([e.verts[0].co.x - cx, e.verts[0].co.y, e.verts[0].co.z], dtype=np.float64)
            pb = np.array([e.verts[1].co.x - cx, e.verts[1].co.y, e.verts[1].co.z], dtype=np.float64)
            mid = 0.5 * (pa + pb)
            seam_ends.append((pa, pb))
            key = (int(round(mid[0] / quant)), int(round(mid[1] / quant)), int(round(mid[2] / quant)))
            buckets.setdefault(key, []).append((pa, pb))

        sym_matched = 0
        for pa, pb in seam_ends:
            ma = np.array([-pa[0], pa[1], pa[2]], dtype=np.float64)
            mb = np.array([-pb[0], pb[1], pb[2]], dtype=np.float64)
            mmid = 0.5 * (ma + mb)
            bx = int(round(mmid[0] / quant))
            by = int(round(mmid[1] / quant))
            bz = int(round(mmid[2] / quant))
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for qa, qb in buckets.get((bx + dx, by + dy, bz + dz), ()):
                            d_same = max(float(np.linalg.norm(ma - qa)), float(np.linalg.norm(mb - qb)))
                            d_flip = max(float(np.linalg.norm(ma - qb)), float(np.linalg.norm(mb - qa)))
                            if min(d_same, d_flip) <= tol:
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                sym_matched += 1

        x_sym_pct = (100.0 * sym_matched / len(seam_ends)) if seam_ends else 100.0
        return quad_loop_pct, v4_straight, v4_total, x_sym_pct
    finally:
        bm.free()


def _compute_linear_stretch_stats(
    positions: np.ndarray, faces_v: np.ndarray, tri_uvs: np.ndarray
) -> tuple[float, float]:
    """Return (pct_over_1_5x, max_stretch) matching foil-core linear SVD distortion telemetry."""
    p0 = positions[faces_v[:, 0]]
    p1 = positions[faces_v[:, 1]]
    p2 = positions[faces_v[:, 2]]
    e1_3d = p1 - p0
    e2_3d = p2 - p0
    cross_3d = np.cross(e1_3d, e2_3d)
    area_3d = 0.5 * np.linalg.norm(cross_3d, axis=1)
    valid_3d = area_3d > 1e-12
    total_3d_area = float(np.sum(area_3d[valid_3d]))

    u1 = tri_uvs[:, 1] - tri_uvs[:, 0]
    u2 = tri_uvs[:, 2] - tri_uvs[:, 0]
    area_2d = 0.5 * np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])
    total_2d_area = float(np.sum(area_2d[valid_3d]))
    scale = np.sqrt(total_3d_area / max(total_2d_area, 1e-16)) if total_2d_area > 1e-16 else 1.0

    a1 = e1_3d[valid_3d]
    a2 = e2_3d[valid_3d]
    areas_v = area_3d[valid_3d]
    l1 = np.linalg.norm(a1, axis=1)
    good = l1 > 1e-12
    if not np.any(good):
        return 0.0, 1.0
    a1 = a1[good]
    a2 = a2[good]
    l1 = l1[good]
    areas_v = areas_v[good]
    u1_v = u1[valid_3d][good]
    u2_v = u2[valid_3d][good]
    n_vec = cross_3d[valid_3d][good]

    x_hat = a1 / l1[:, None]
    z_hat = n_vec / np.maximum(np.linalg.norm(n_vec, axis=1, keepdims=True), 1e-12)
    y_hat = np.cross(z_hat, x_hat)

    m00 = l1
    m01 = np.einsum("ij,ij->i", a2, x_hat)
    m11 = np.einsum("ij,ij->i", a2, y_hat)
    det_dm = m00 * m11
    nz = np.abs(det_dm) > 1e-12
    if not np.any(nz):
        return 0.0, 1.0

    m00, m01, m11, det_dm = m00[nz], m01[nz], m11[nz], det_dm[nz]
    areas_v = areas_v[nz]
    ds = np.stack([u1_v[nz], u2_v[nz]], axis=-1) * scale

    dm_inv = np.zeros((len(m00), 2, 2), dtype=np.float64)
    dm_inv[:, 0, 0] = 1.0 / m00
    dm_inv[:, 0, 1] = -m01 / det_dm
    dm_inv[:, 1, 1] = 1.0 / m11

    jacs = np.einsum("fij,fjk->fik", ds, dm_inv)
    svs = np.linalg.svd(jacs, compute_uv=False)
    s1 = np.maximum(svs[:, 0], 1e-8)
    s2 = np.maximum(svs[:, 1], 1e-8)
    lin = np.minimum(np.maximum(s1, 1.0 / s2), 99.9)

    over_area = float(np.sum(areas_v[lin > 1.5]))
    worst = float(max(1.0, np.max(lin)))
    pct_over = (100.0 * over_area / total_3d_area) if total_3d_area > 1e-12 else 0.0
    return pct_over, worst


def run_eval() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blender_addon.register()
    results: dict[str, dict] = {}
    try:
        for name in TARGET_OBJECTS:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH":
                raise RuntimeError(f"Expected mesh object '{name}' in organic.blend")

            mesh = obj.data
            orig_uv_name = mesh.uv_layers.active.name if mesh.uv_layers.active else mesh.uv_layers[0].name
            etm._clone_uv_layer(mesh, orig_uv_name, "UV_GroundTruth")

            for e in mesh.edges:
                e.use_seam = False

            if "UV_Foil" in mesh.uv_layers:
                mesh.uv_layers.remove(mesh.uv_layers["UV_Foil"])
            foil_layer = mesh.uv_layers.new(name="UV_Foil", do_init=False)
            mesh.uv_layers.active = foil_layer

            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            settings = bpy.context.scene.autouv_settings
            settings.respect_seams = False
            settings.mark_output_seams = False
            settings.selected_only = False
            settings.target_islands = 0
            settings.min_island_faces = 6

            orig_poly_count = len(mesh.polygons)
            orig_quad_count = sum(1 for p in mesh.polygons if len(p.vertices) == 4)

            bpy.ops.object.mode_set(mode="EDIT")
            t0 = time.perf_counter()
            op_res = bpy.ops.uv.autouv_unwrap_organic()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bpy.ops.object.mode_set(mode="OBJECT")
            assert op_res == {"FINISHED"}, f"{name}: uv.autouv_unwrap_organic returned {op_res}"

            audit_foil = etm._check_quad_loop_consistency(obj, "UV_Foil")
            assert audit_foil["poly_count"] == orig_poly_count, f"{name}: polygon count changed"
            assert audit_foil["quad_count"] == orig_quad_count, f"{name}: quad count changed"

            pos_gt, faces_gt, uvs_gt, _ = etm._extract_mesh_and_uv_buffers(obj, "UV_GroundTruth")
            pos_fl, faces_fl, uvs_fl, _ = etm._extract_mesh_and_uv_buffers(obj, "UV_Foil")

            gt_metrics, gt_charts, gt_seams = etm.evaluate_uv_layer(pos_gt, faces_gt, uvs_gt)
            fl_metrics, fl_charts, fl_seams = etm.evaluate_uv_layer(pos_fl, faces_fl, uvs_fl)
            fl_metrics["runtime_ms"] = elapsed_ms

            gt_qalign, gt_v4_s, gt_v4_t, gt_xsym = _compute_quad_loop_and_sym_metrics(obj, "UV_GroundTruth")
            fl_qalign, fl_v4_s, fl_v4_t, fl_xsym = _compute_quad_loop_and_sym_metrics(obj, "UV_Foil")
            gt_over, gt_max_s = _compute_linear_stretch_stats(pos_gt, faces_gt, uvs_gt)
            fl_over, fl_max_s = _compute_linear_stretch_stats(pos_fl, faces_fl, uvs_fl)

            gt_metrics.update({
                "quad_loop_align_pct": gt_qalign,
                "v4_straight": gt_v4_s,
                "v4_total": gt_v4_t,
                "x_sym_seam_pct": gt_xsym,
                "pct_over_1_5x": gt_over,
                "max_stretch": gt_max_s,
            })
            fl_metrics.update({
                "quad_loop_align_pct": fl_qalign,
                "v4_straight": fl_v4_s,
                "v4_total": fl_v4_t,
                "x_sym_seam_pct": fl_xsym,
                "pct_over_1_5x": fl_over,
                "max_stretch": fl_max_s,
            })

            seam_match = etm._seam_match(fl_seams, gt_seams)

            # Collect sorted polygon counts per UV island (for quick structure inspection)
            mesh.calc_loop_triangles()
            poly_charts: dict[int, set[int]] = {}
            for f_idx, c_idx in enumerate(fl_charts):
                pid = int(mesh.loop_triangles[f_idx].polygon_index)
                poly_charts.setdefault(int(c_idx), set()).add(pid)
            fl_polys_per_chart = sorted((len(ps) for ps in poly_charts.values()), reverse=True)
            fl_metrics["island_poly_counts"] = fl_polys_per_chart

            left_panel = etm._render_uv_panel(pos_gt, faces_gt, uvs_gt, gt_charts, gt_seams, size=1024)
            right_panel = etm._render_uv_panel(pos_fl, faces_fl, uvs_fl, fl_charts, fl_seams, size=1024)
            png_path = OUT_DIR / f"organic_{name}.png"
            etm._save_side_by_side_png(png_path, left_panel, right_panel)

            results[name] = {
                "gt": gt_metrics,
                "foil": fl_metrics,
                "seam_match": seam_match,
                "compare_png": str(png_path),
            }

        print("\n=== ORGANIC UV EVALUATION (Left=UV_GroundTruth, Right=UV_Foil) ===")
        header = (
            "| Mesh | Variant | Islands | IntSeams | QuadLoop% | XSym% | Seam F1 | Seam IoU | "
            ">1.5x% | MaxStr | SD Mean | Pack Cov | Flips | Overlap% | Time(ms) |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        print(header)
        print(sep)

        for name in TARGET_OBJECTS:
            r = results[name]
            gt = r["gt"]
            fl = r["foil"]
            sm = r["seam_match"]
            print(
                f"| {name} | GT | {gt['chart_count']} | {gt['interior_seam_edges']} | "
                f"{gt['quad_loop_align_pct']:.1f}% | {gt['x_sym_seam_pct']:.1f}% | 1.000 | 1.000 | "
                f"{gt['pct_over_1_5x']:.1f}% | {gt['max_stretch']:.2f}x | {gt['sym_dirichlet_mean']:.3f} | "
                f"{gt['pack_coverage']:.3f} | {gt['flipped_tris']} | {gt['overlap_pct']:.2f}% | - |"
            )
            print(
                f"| {name} | Foil | {fl['chart_count']} | {fl['interior_seam_edges']} | "
                f"{fl['quad_loop_align_pct']:.1f}% | {fl['x_sym_seam_pct']:.1f}% | {sm['f1']:.3f} | {sm['iou']:.3f} | "
                f"{fl['pct_over_1_5x']:.1f}% | {fl['max_stretch']:.2f}x | {fl['sym_dirichlet_mean']:.3f} | "
                f"{fl['pack_coverage']:.3f} | {fl['flipped_tris']} | {fl['overlap_pct']:.2f}% | {fl['runtime_ms']:.1f} |"
            )

        print("\n=== ISLAND POLY COUNTS (UV_Foil, descending) ===")
        for name in TARGET_OBJECTS:
            counts = results[name]["foil"]["island_poly_counts"]
            print(f"{name} ({len(counts)} islands): {counts}")

        n = float(len(TARGET_OBJECTS))
        avg_gt = {
            k: sum(results[m]["gt"][k] for m in TARGET_OBJECTS) / n
            for k in (
                "chart_count", "interior_seam_edges", "quad_loop_align_pct", "x_sym_seam_pct",
                "pct_over_1_5x", "max_stretch", "sym_dirichlet_mean", "pack_coverage", "flipped_tris", "overlap_pct",
            )
        }
        avg_fl = {
            k: sum(results[m]["foil"][k] for m in TARGET_OBJECTS) / n
            for k in (
                "chart_count", "interior_seam_edges", "quad_loop_align_pct", "x_sym_seam_pct",
                "pct_over_1_5x", "max_stretch", "sym_dirichlet_mean", "pack_coverage", "flipped_tris", "overlap_pct",
                "runtime_ms",
            )
        }
        avg_sm = {k: sum(results[m]["seam_match"][k] for m in TARGET_OBJECTS) / n for k in ("f1", "iou")}
        print(
            f"| AVERAGE | GT | {avg_gt['chart_count']:.1f} | {avg_gt['interior_seam_edges']:.1f} | "
            f"{avg_gt['quad_loop_align_pct']:.1f}% | {avg_gt['x_sym_seam_pct']:.1f}% | 1.000 | 1.000 | "
            f"{avg_gt['pct_over_1_5x']:.1f}% | {avg_gt['max_stretch']:.2f}x | {avg_gt['sym_dirichlet_mean']:.3f} | "
            f"{avg_gt['pack_coverage']:.3f} | {avg_gt['flipped_tris']:.1f} | {avg_gt['overlap_pct']:.2f}% | - |"
        )
        print(
            f"| AVERAGE | Foil | {avg_fl['chart_count']:.1f} | {avg_fl['interior_seam_edges']:.1f} | "
            f"{avg_fl['quad_loop_align_pct']:.1f}% | {avg_fl['x_sym_seam_pct']:.1f}% | {avg_sm['f1']:.3f} | {avg_sm['iou']:.3f} | "
            f"{avg_fl['pct_over_1_5x']:.1f}% | {avg_fl['max_stretch']:.2f}x | {avg_fl['sym_dirichlet_mean']:.3f} | "
            f"{avg_fl['pack_coverage']:.3f} | {avg_fl['flipped_tris']:.1f} | {avg_fl['overlap_pct']:.2f}% | {avg_fl['runtime_ms']:.1f} |"
        )

        out_json = OUT_DIR / "organic_latest_metrics.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved metrics to {out_json}")
    finally:
        blender_addon.unregister()


if __name__ == "__main__":
    run_eval()
