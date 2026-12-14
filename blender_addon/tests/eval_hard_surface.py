from __future__ import annotations

from collections import Counter
import json
import math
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
import eval_organic as eo
import eval_test_model as etm

TARGET_OBJECTS = ["Drill", "Camera", "cannon"]
OUT_DIR = TESTS_DIR / "out"


def _compute_strip_and_aabb_metrics(
    tri_uvs: np.ndarray, chart_ids: np.ndarray
) -> tuple[float, float]:
    """Return area-weighted (aabb_fill_pct, axis_aligned_strip_pct) across UV islands."""
    tan_5 = math.tan(math.radians(5.0))
    charts: dict[int, list[int]] = {}
    for fi, cid in enumerate(chart_ids.tolist()):
        charts.setdefault(int(cid), []).append(fi)

    total_area = 0.0
    weighted_fill = 0.0
    aligned_area = 0.0

    for fids in charts.values():
        tris = tri_uvs[fids]
        pts = tris.reshape(-1, 2)
        u_min, v_min = pts.min(axis=0)
        u_max, v_max = pts.max(axis=0)
        aabb_area = max(float((u_max - u_min) * (v_max - v_min)), 1e-12)

        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        area_2d = float(np.sum(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])))
        if area_2d <= 1e-12:
            continue

        aabb_fill = min(max(area_2d / aabb_area, 0.0), 1.0)
        total_area += area_2d
        weighted_fill += area_2d * aabb_fill

        # Extract UV-space boundary edges for this island to measure axis alignment.
        edge_counts: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
        edge_coords: dict[tuple[tuple[int, int], tuple[int, int]], tuple[np.ndarray, np.ndarray]] = {}
        for tri in tris:
            for k in range(3):
                p0 = tri[k]
                p1 = tri[(k + 1) % 3]
                q0 = (int(round(float(p0[0]) * 100000.0)), int(round(float(p0[1]) * 100000.0)))
                q1 = (int(round(float(p1[0]) * 100000.0)), int(round(float(p1[1]) * 100000.0)))
                key = (q0, q1) if q0 <= q1 else (q1, q0)
                edge_counts[key] += 1
                if key not in edge_coords:
                    edge_coords[key] = (p0, p1)

        bnd_len = 0.0
        aligned_len = 0.0
        for key, cnt in edge_counts.items():
            if cnt != 1:
                continue
            p0, p1 = edge_coords[key]
            du = abs(float(p1[0] - p0[0]))
            dv = abs(float(p1[1] - p0[1]))
            elen = math.hypot(du, dv)
            if elen <= 1e-9:
                continue
            bnd_len += elen
            if dv <= tan_5 * du or du <= tan_5 * dv:
                aligned_len += elen

        aligned_frac = (aligned_len / bnd_len) if bnd_len > 1e-9 else 0.0
        if aabb_fill >= 0.70 and aligned_frac >= 0.65:
            aligned_area += area_2d

    if total_area <= 1e-12:
        return 0.0, 0.0
    return (100.0 * weighted_fill / total_area), (100.0 * aligned_area / total_area)


def run_eval(classic_mode: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blender_addon.register()
    results: dict[str, dict] = {}
    mode_label = "CLASSIC" if classic_mode else "SMART (Hard Surface)"
    try:
        for name in TARGET_OBJECTS:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH":
                raise RuntimeError(f"Expected mesh object '{name}' in hard_surface.blend")

            obj.hide_viewport = False
            obj.hide_set(False)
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
            if classic_mode:
                settings.resolution = "2048"
                settings.margin_px = 8
                settings.straighten_strips = True
                settings.axis_align_rects = True
                settings.straighten_tolerance = 3.5
                settings.symmetry_x = False
                settings.fast_mode = False
                settings.seam_bias = "BALANCED"
                settings.join_islands = 0.25

            orig_poly_count = len(mesh.polygons)
            orig_quad_count = sum(1 for p in mesh.polygons if len(p.vertices) == 4)

            bpy.ops.object.mode_set(mode="EDIT")
            t0 = time.perf_counter()
            if classic_mode:
                op_res = bpy.ops.uv.autouv_unwrap_classic()
            else:
                op_res = bpy.ops.uv.autouv_unwrap_smart()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bpy.ops.object.mode_set(mode="OBJECT")
            assert op_res == {"FINISHED"}, f"{name}: unwrap returned {op_res}"

            audit_foil = etm._check_quad_loop_consistency(obj, "UV_Foil")
            assert audit_foil["poly_count"] == orig_poly_count, f"{name}: polygon count changed"
            assert audit_foil["quad_count"] == orig_quad_count, f"{name}: quad count changed"

            pos_gt, faces_gt, uvs_gt, _ = etm._extract_mesh_and_uv_buffers(obj, "UV_GroundTruth")
            pos_fl, faces_fl, uvs_fl, _ = etm._extract_mesh_and_uv_buffers(obj, "UV_Foil")

            gt_metrics, gt_charts, gt_seams = etm.evaluate_uv_layer(pos_gt, faces_gt, uvs_gt)
            fl_metrics, fl_charts, fl_seams = etm.evaluate_uv_layer(pos_fl, faces_fl, uvs_fl)
            fl_metrics["runtime_ms"] = elapsed_ms

            gt_qalign, gt_v4_s, gt_v4_t, _ = eo._compute_quad_loop_and_sym_metrics(obj, "UV_GroundTruth")
            fl_qalign, fl_v4_s, fl_v4_t, _ = eo._compute_quad_loop_and_sym_metrics(obj, "UV_Foil")
            gt_over, gt_max_s = eo._compute_linear_stretch_stats(pos_gt, faces_gt, uvs_gt)
            fl_over, fl_max_s = eo._compute_linear_stretch_stats(pos_fl, faces_fl, uvs_fl)
            gt_aabb, gt_aligned = _compute_strip_and_aabb_metrics(uvs_gt, gt_charts)
            fl_aabb, fl_aligned = _compute_strip_and_aabb_metrics(uvs_fl, fl_charts)

            gt_metrics.update({
                "quad_loop_align_pct": gt_qalign,
                "v4_straight": gt_v4_s,
                "v4_total": gt_v4_t,
                "aabb_fill_pct": gt_aabb,
                "axis_aligned_strip_pct": gt_aligned,
                "pct_over_1_5x": gt_over,
                "max_stretch": gt_max_s,
            })
            fl_metrics.update({
                "quad_loop_align_pct": fl_qalign,
                "v4_straight": fl_v4_s,
                "v4_total": fl_v4_t,
                "aabb_fill_pct": fl_aabb,
                "axis_aligned_strip_pct": fl_aligned,
                "pct_over_1_5x": fl_over,
                "max_stretch": fl_max_s,
            })

            seam_match = etm._seam_match(fl_seams, gt_seams)

            mesh.calc_loop_triangles()
            poly_charts: dict[int, set[int]] = {}
            for f_idx, c_idx in enumerate(fl_charts):
                pid = int(mesh.loop_triangles[f_idx].polygon_index)
                poly_charts.setdefault(int(c_idx), set()).add(pid)
            fl_polys_per_chart = sorted((len(ps) for ps in poly_charts.values()), reverse=True)
            fl_metrics["island_poly_counts"] = fl_polys_per_chart

            png_path = OUT_DIR / f"hs_{name}.png"
            if not classic_mode:
                left_panel = etm._render_uv_panel(pos_gt, faces_gt, uvs_gt, gt_charts, gt_seams, size=1024)
                right_panel = etm._render_uv_panel(pos_fl, faces_fl, uvs_fl, fl_charts, fl_seams, size=1024)
                etm._save_side_by_side_png(png_path, left_panel, right_panel)

            results[name] = {
                "gt": gt_metrics,
                "foil": fl_metrics,
                "seam_match": seam_match,
                "compare_png": str(png_path),
            }

        print(f"\n=== HARD-SURFACE UV EVALUATION [{mode_label}] (Left=UV_GroundTruth, Right=UV_Foil) ===")
        header = (
            "| Mesh | Variant | Islands | IntSeams | QuadLoop% | AABBFill% | AlignStrip% | "
            "Seam F1 | Seam IoU | >1.5x% | MaxStr | SD Mean | SD p95 | Pack Cov | Flips | Overlap% | Time(ms) |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        print(header)
        print(sep)

        for name in TARGET_OBJECTS:
            r = results[name]
            gt = r["gt"]
            fl = r["foil"]
            sm = r["seam_match"]
            print(
                f"| {name} | GT | {gt['chart_count']} | {gt['interior_seam_edges']} | "
                f"{gt['quad_loop_align_pct']:.1f}% | {gt['aabb_fill_pct']:.1f}% | {gt['axis_aligned_strip_pct']:.1f}% | "
                f"1.000 | 1.000 | {gt['pct_over_1_5x']:.1f}% | {gt['max_stretch']:.2f}x | "
                f"{gt['sym_dirichlet_mean']:.3f} | {gt['sym_dirichlet_p95']:.3f} | "
                f"{gt['pack_coverage']:.3f} | {gt['flipped_tris']} | {gt['overlap_pct']:.2f}% | - |"
            )
            print(
                f"| {name} | Foil | {fl['chart_count']} | {fl['interior_seam_edges']} | "
                f"{fl['quad_loop_align_pct']:.1f}% | {fl['aabb_fill_pct']:.1f}% | {fl['axis_aligned_strip_pct']:.1f}% | "
                f"{sm['f1']:.3f} | {sm['iou']:.3f} | {fl['pct_over_1_5x']:.1f}% | {fl['max_stretch']:.2f}x | "
                f"{fl['sym_dirichlet_mean']:.3f} | {fl['sym_dirichlet_p95']:.3f} | "
                f"{fl['pack_coverage']:.3f} | {fl['flipped_tris']} | {fl['overlap_pct']:.2f}% | {fl['runtime_ms']:.1f} |"
            )

        n = float(len(TARGET_OBJECTS))
        keys = (
            "chart_count", "interior_seam_edges", "quad_loop_align_pct", "aabb_fill_pct",
            "axis_aligned_strip_pct", "pct_over_1_5x", "max_stretch", "sym_dirichlet_mean",
            "sym_dirichlet_p95", "pack_coverage", "flipped_tris", "overlap_pct",
        )
        avg_gt = {k: sum(results[m]["gt"][k] for m in TARGET_OBJECTS) / n for k in keys}
        avg_fl = {k: sum(results[m]["foil"][k] for m in TARGET_OBJECTS) / n for k in (*keys, "runtime_ms")}
        avg_sm = {k: sum(results[m]["seam_match"][k] for m in TARGET_OBJECTS) / n for k in ("f1", "iou")}
        print(
            f"| AVERAGE | GT | {avg_gt['chart_count']:.1f} | {avg_gt['interior_seam_edges']:.1f} | "
            f"{avg_gt['quad_loop_align_pct']:.1f}% | {avg_gt['aabb_fill_pct']:.1f}% | {avg_gt['axis_aligned_strip_pct']:.1f}% | "
            f"1.000 | 1.000 | {avg_gt['pct_over_1_5x']:.1f}% | {avg_gt['max_stretch']:.2f}x | "
            f"{avg_gt['sym_dirichlet_mean']:.3f} | {avg_gt['sym_dirichlet_p95']:.3f} | "
            f"{avg_gt['pack_coverage']:.3f} | {avg_gt['flipped_tris']:.1f} | {avg_gt['overlap_pct']:.2f}% | - |"
        )
        print(
            f"| AVERAGE | Foil | {avg_fl['chart_count']:.1f} | {avg_fl['interior_seam_edges']:.1f} | "
            f"{avg_fl['quad_loop_align_pct']:.1f}% | {avg_fl['aabb_fill_pct']:.1f}% | {avg_fl['axis_aligned_strip_pct']:.1f}% | "
            f"{avg_sm['f1']:.3f} | {avg_sm['iou']:.3f} | {avg_fl['pct_over_1_5x']:.1f}% | {avg_fl['max_stretch']:.2f}x | "
            f"{avg_fl['sym_dirichlet_mean']:.3f} | {avg_fl['sym_dirichlet_p95']:.3f} | "
            f"{avg_fl['pack_coverage']:.3f} | {avg_fl['flipped_tris']:.1f} | {avg_fl['overlap_pct']:.2f}% | {avg_fl['runtime_ms']:.1f} |"
        )

        print("\n=== ISLAND POLY COUNTS (UV_Foil, top 15 descending) ===")
        for name in TARGET_OBJECTS:
            counts = results[name]["foil"]["island_poly_counts"]
            print(f"{name} ({len(counts)} islands): {counts[:15]}")

        out_name = "hard_surface_classic_metrics.json" if classic_mode else "hard_surface_latest_metrics.json"
        out_json = OUT_DIR / out_name
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved metrics to {out_json}")
    finally:
        blender_addon.unregister()


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    run_eval(classic_mode=("--classic" in argv))
