from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import bmesh
import bpy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import blender_addon

TARGET_OBJECTS = ["Skull", "Barrel", "BarberShopChair"]
OUT_DIR = Path(__file__).resolve().parent / "out"
RASTER_RES = 1024
UV_QUANT_SCALE = 100000.0  # 1e-5 quantization for matching UV coordinates


def _first_vertex_at_each_place(verts: np.ndarray) -> np.ndarray:
    _, first_index, inverse = np.unique(
        verts + 0.0, axis=0, return_index=True, return_inverse=True
    )
    return first_index[inverse.reshape(-1)].astype(np.int64)


def _extract_mesh_and_uv_buffers(
    obj: bpy.types.Object, uv_layer_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Return welded-aware vertex positions, tri indices, tri-corner UVs (F, 3, 2), and loop IDs."""
    mesh = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.faces.index_update()

        uv_layer = bm.loops.layers.uv.get(uv_layer_name)
        if uv_layer is None:
            raise RuntimeError(f"{obj.name}: UV layer '{uv_layer_name}' not found")

        loop_tris = bm.calc_loop_triangles()
        positions = np.array([v.co for v in bm.verts], dtype=np.float64)
        faces_v = np.array(
            [(l0.vert.index, l1.vert.index, l2.vert.index) for (l0, l1, l2) in loop_tris],
            dtype=np.int64,
        )
        tri_uvs = np.empty((len(loop_tris), 3, 2), dtype=np.float64)
        tri_poly_ids = []
        for idx, (l0, l1, l2) in enumerate(loop_tris):
            tri_uvs[idx, 0] = (l0[uv_layer].uv.x, l0[uv_layer].uv.y)
            tri_uvs[idx, 1] = (l1[uv_layer].uv.x, l1[uv_layer].uv.y)
            tri_uvs[idx, 2] = (l2[uv_layer].uv.x, l2[uv_layer].uv.y)
            tri_poly_ids.append((l0.face.index, id(l0), id(l1), id(l2)))
        return positions, faces_v, tri_uvs, tri_poly_ids
    finally:
        bm.free()


def _check_quad_loop_consistency(obj: bpy.types.Object, uv_layer_name: str) -> dict:
    """Audit whether shared BMLoops across triangulated quads/n-gons share identical UVs."""
    mesh = obj.data
    uv_layer = mesh.uv_layers.get(uv_layer_name)
    if uv_layer is None:
        return {"missing_uv_layer": True}
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm_uv = bm.loops.layers.uv.get(uv_layer_name)
        tris = bm.calc_loop_triangles()
        seen_loop_uvs: dict[int, tuple[float, float]] = {}
        mismatches = 0
        for tri in tris:
            for loop in tri:
                key = loop.index
                uv = (float(loop[bm_uv].uv.x), float(loop[bm_uv].uv.y))
                if key in seen_loop_uvs:
                    prev = seen_loop_uvs[key]
                    if abs(prev[0] - uv[0]) > 1e-6 or abs(prev[1] - uv[1]) > 1e-6:
                        mismatches += 1
                else:
                    seen_loop_uvs[key] = uv
        return {
            "missing_uv_layer": False,
            "shared_loop_uv_mismatches": mismatches,
            "poly_count": len(bm.faces),
            "quad_count": sum(1 for f in bm.faces if len(f.verts) == 4),
            "ngon_count": sum(1 for f in bm.faces if len(f.verts) > 4),
            "seams_marked": sum(1 for e in bm.edges if e.seam),
        }
    finally:
        bm.free()


def _quant_uv(uv: np.ndarray) -> tuple[int, int]:
    return (int(round(float(uv[0]) * UV_QUANT_SCALE)), int(round(float(uv[1]) * UV_QUANT_SCALE)))


def _compute_charts_and_seams(
    positions: np.ndarray, faces_v: np.ndarray, tri_uvs: np.ndarray
) -> tuple[np.ndarray, set[tuple[int, int]], set[tuple[int, int]]]:
    """Compute per-triangle chart IDs, interior seam edges, and all boundary/seam edges."""
    first_v = _first_vertex_at_each_place(positions)
    welded_faces = first_v[faces_v]
    n_faces = len(welded_faces)

    # Map undirected 3D edge -> list of (face_idx, q_uv_va, q_uv_vb)
    edge_incidents: dict[tuple[int, int], list[tuple[int, tuple[int, int], tuple[int, int]]]] = defaultdict(list)
    for fi in range(n_faces):
        fv = welded_faces[fi]
        fuv = tri_uvs[fi]
        for k in range(3):
            nk = (k + 1) % 3
            va, vb = int(fv[k]), int(fv[nk])
            qa, qb = _quant_uv(fuv[k]), _quant_uv(fuv[nk])
            if va <= vb:
                edge_incidents[(va, vb)].append((fi, qa, qb))
            else:
                edge_incidents[(vb, va)].append((fi, qb, qa))

    adj: list[list[int]] = [[] for _ in range(n_faces)]
    interior_seams: set[tuple[int, int]] = set()
    all_chart_boundary_edges: set[tuple[int, int]] = set()

    for ekey, inc in edge_incidents.items():
        if len(inc) == 2:
            (f0, qa0, qb0), (f1, qa1, qb1) = inc
            if qa0 == qa1 and qb0 == qb1:
                adj[f0].append(f1)
                adj[f1].append(f0)
            else:
                interior_seams.add(ekey)
                all_chart_boundary_edges.add(ekey)
        else:
            # Boundary or non-manifold edge; connect matching UV pairs if any, and mark boundary
            all_chart_boundary_edges.add(ekey)
            by_uv: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
            for fi, qa, qb in inc:
                by_uv[(qa, qb)].append(fi)
            for group in by_uv.values():
                if len(group) >= 2:
                    base = group[0]
                    for other in group[1:]:
                        adj[base].append(other)
                        adj[other].append(base)
            if len(by_uv) > 1:
                interior_seams.add(ekey)

    chart_ids = np.full(n_faces, -1, dtype=np.int64)
    cid = 0
    for start in range(n_faces):
        if chart_ids[start] != -1:
            continue
        q = deque([start])
        chart_ids[start] = cid
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if chart_ids[nxt] == -1:
                    chart_ids[nxt] = cid
                    q.append(nxt)
        cid += 1

    return chart_ids, interior_seams, all_chart_boundary_edges


def _rasterize_uv_counts(tri_uvs: np.ndarray, resolution: int = RASTER_RES) -> tuple[np.ndarray, float, float]:
    """Rasterize triangle interiors onto [0, resolution)^2 and return counts, union_cov, overlap_pct."""
    counts = np.zeros((resolution, resolution), dtype=np.int32)
    pts = tri_uvs * float(resolution)
    t0 = pts[:, 0]
    t1 = pts[:, 1]
    t2 = pts[:, 2]

    for fi in range(len(tri_uvs)):
        x0, y0 = t0[fi]
        x1, y1 = t1[fi]
        x2, y2 = t2[fi]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area2) <= 1e-8 or not np.isfinite(area2):
            continue
        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(resolution - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(resolution - 1, int(np.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) / area2
        w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) / area2
        w2 = 1.0 - w0 - w1
        inside = (w0 > 1e-4) & (w1 > 1e-4) & (w2 > 1e-4)
        counts[min_y : max_y + 1, min_x : max_x + 1] += inside.astype(np.int32)

    occupied = int(np.sum(counts >= 1))
    overlapped = int(np.sum(counts >= 2))
    total_pixels = float(resolution * resolution)
    union_coverage = occupied / total_pixels
    overlap_pct = (100.0 * overlapped / float(occupied)) if occupied > 0 else 0.0
    return counts, union_coverage, overlap_pct


def _compute_seam_turn_stats(
    positions: np.ndarray, interior_seams: set[tuple[int, int]], chart_ids: np.ndarray, faces_v: np.ndarray
) -> tuple[float, float]:
    first_v = _first_vertex_at_each_place(positions)
    welded_faces = first_v[faces_v]
    edge_charts: dict[tuple[int, int], set[int]] = defaultdict(set)
    for fi in range(len(welded_faces)):
        fv = welded_faces[fi]
        cid = int(chart_ids[fi])
        for k in range(3):
            va, vb = int(fv[k]), int(fv[(k + 1) % 3])
            ekey = (va, vb) if va <= vb else (vb, va)
            if ekey in interior_seams:
                edge_charts[ekey].add(cid)

    vert_nbrs: dict[int, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
    for (va, vb), cids in edge_charts.items():
        if len(cids) != 2:
            continue
        pair = tuple(sorted(cids))
        vert_nbrs[va].append((vb, pair))
        vert_nbrs[vb].append((va, pair))

    turns = []
    for v, nbrs in vert_nbrs.items():
        if len(nbrs) != 2 or nbrs[0][1] != nbrs[1][1]:
            continue
        d1 = positions[v] - positions[nbrs[0][0]]
        d2 = positions[nbrs[1][0]] - positions[v]
        l1 = float(np.linalg.norm(d1))
        l2 = float(np.linalg.norm(d2))
        if l1 <= 1e-12 or l2 <= 1e-12:
            continue
        cos_a = float(np.clip(np.dot(d1 / l1, d2 / l2), -1.0, 1.0))
        turns.append(float(np.degrees(np.arccos(cos_a))))

    if not turns:
        return 0.0, 0.0
    arr = np.asarray(turns, dtype=np.float64)
    return float(arr.mean()), float(100.0 * np.mean(arr > 45.0))


def evaluate_uv_layer(
    positions: np.ndarray,
    faces_v: np.ndarray,
    tri_uvs: np.ndarray,
) -> tuple[dict, np.ndarray, set[tuple[int, int]]]:
    """Compute quantitative UV quality metrics for one UV layer."""
    n_faces = len(faces_v)
    finite_ok = bool(np.isfinite(tri_uvs).all())
    in_bounds = bool(
        finite_ok
        and np.all(tri_uvs[:, :, 0] >= -1e-4)
        and np.all(tri_uvs[:, :, 0] <= 1.0 + 1e-4)
        and np.all(tri_uvs[:, :, 1] >= -1e-4)
        and np.all(tri_uvs[:, :, 1] <= 1.0 + 1e-4)
    )

    p0 = positions[faces_v[:, 0]]
    p1 = positions[faces_v[:, 1]]
    p2 = positions[faces_v[:, 2]]
    e1_3d = p1 - p0
    e2_3d = p2 - p0
    cross_3d = np.cross(e1_3d, e2_3d)
    area_3d = 0.5 * np.linalg.norm(cross_3d, axis=1)
    valid_3d = area_3d > 1e-12
    total_3d_area = float(np.sum(area_3d[valid_3d]))

    q0 = tri_uvs[:, 0]
    q1 = tri_uvs[:, 1]
    q2 = tri_uvs[:, 2]
    u1 = q1 - q0
    u2 = q2 - q0
    signed_area_2d = 0.5 * (u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])

    chart_ids, interior_seams, all_boundary_edges = _compute_charts_and_seams(
        positions, faces_v, tri_uvs
    )
    chart_count = int(chart_ids.max() + 1) if n_faces > 0 else 0

    abs_flipped_tris = int(np.sum(valid_3d & (signed_area_2d <= 1e-12)))
    flipped_mask = np.zeros(n_faces, dtype=bool)
    for cid in range(chart_count):
        mask = chart_ids == cid
        chart_sum = float(np.sum(signed_area_2d[mask & valid_3d]))
        sign = 1.0 if chart_sum >= 0.0 else -1.0
        flipped_mask |= mask & valid_3d & ((signed_area_2d * sign) <= 1e-12)

    flipped_tris = int(np.sum(flipped_mask))
    valid_count = max(1, int(np.sum(valid_3d)))
    flipped_pct = 100.0 * flipped_tris / float(valid_count)

    total_2d_area = float(np.sum(np.abs(signed_area_2d[valid_3d])))
    scale = np.sqrt(total_3d_area / max(total_2d_area, 1e-16)) if total_2d_area > 1e-16 else 1.0

    sd_vals = np.full(n_faces, 1e4, dtype=np.float64)
    ang_vals = np.full(n_faces, 1e4, dtype=np.float64)
    density_vals = np.zeros(n_faces, dtype=np.float64)

    for fi in np.where(valid_3d)[0]:
        a1 = e1_3d[fi]
        a2 = e2_3d[fi]
        l1 = float(np.linalg.norm(a1))
        if l1 <= 1e-12:
            continue
        x_hat = a1 / l1
        n_vec = cross_3d[fi]
        z_hat = n_vec / max(float(np.linalg.norm(n_vec)), 1e-12)
        y_hat = np.cross(z_hat, x_hat)
        dm = np.array(
            [[l1, float(np.dot(a2, x_hat))], [0.0, float(np.dot(a2, y_hat))]],
            dtype=np.float64,
        )
        ds = np.array([[u1[fi, 0], u2[fi, 0]], [u1[fi, 1], u2[fi, 1]]], dtype=np.float64) * scale
        det_dm = dm[0, 0] * dm[1, 1]
        if abs(det_dm) <= 1e-12:
            continue
        jacobian = ds @ np.linalg.inv(dm)
        s1, s2 = np.linalg.svd(jacobian, compute_uv=False)
        s1 = max(float(s1), 1e-8)
        s2 = max(float(s2), 1e-8)
        sd = 0.5 * (s1 * s1 + 1.0 / (s1 * s1) + s2 * s2 + 1.0 / (s2 * s2))
        sd_vals[fi] = min(sd, 1e4)
        ang_vals[fi] = min(0.5 * (s1 / s2 + s2 / s1), 1e4)
        density_vals[fi] = np.sqrt(max(abs(signed_area_2d[fi]), 0.0) / area_3d[fi])

    w = area_3d[valid_3d]
    w_sum = max(float(np.sum(w)), 1e-12)
    sym_dirichlet_mean = float(np.sum(sd_vals[valid_3d] * w) / w_sum)
    sym_dirichlet_p95 = float(np.percentile(sd_vals[valid_3d], 95))
    angle_dist_mean = float(np.sum(ang_vals[valid_3d] * w) / w_sum)

    dens_valid = density_vals[valid_3d]
    d_mean = float(np.sum(dens_valid * w) / w_sum)
    d_var = float(np.sum(((dens_valid - d_mean) ** 2) * w) / w_sum)
    texel_density_cv = float(np.sqrt(d_var) / max(d_mean, 1e-12))

    _, union_cov, overlap_pct = _rasterize_uv_counts(tri_uvs, RASTER_RES)
    seam_turn_mean_deg, seam_sharp_turn_pct = _compute_seam_turn_stats(
        positions, interior_seams, chart_ids, faces_v
    )

    metrics = {
        "finite": finite_ok,
        "in_bounds": in_bounds,
        "chart_count": chart_count,
        "interior_seam_edges": len(interior_seams),
        "boundary_seam_edges": len(all_boundary_edges),
        "seam_turn_mean_deg": seam_turn_mean_deg,
        "seam_sharp_turn_pct": seam_sharp_turn_pct,
        "sym_dirichlet_mean": sym_dirichlet_mean,
        "sym_dirichlet_p95": sym_dirichlet_p95,
        "angle_dist_mean": angle_dist_mean,
        "texel_density_cv": texel_density_cv,
        "pack_area_sum": total_2d_area,
        "pack_coverage": union_cov,
        "flipped_tris": flipped_tris,
        "abs_flipped_tris": abs_flipped_tris,
        "flipped_pct": flipped_pct,
        "overlap_pct": overlap_pct,
    }
    return metrics, chart_ids, interior_seams


def _seam_match(foil_seams: set[tuple[int, int]], gt_seams: set[tuple[int, int]]) -> dict:
    inter = len(foil_seams & gt_seams)
    union = len(foil_seams | gt_seams)
    prec = (inter / len(foil_seams)) if foil_seams else (1.0 if not gt_seams else 0.0)
    rec = (inter / len(gt_seams)) if gt_seams else (1.0 if not foil_seams else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    iou = (inter / union) if union > 0 else 1.0
    return {
        "intersection": inter,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "iou": iou,
    }


def _chart_palette(n_charts: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    colors = np.zeros((max(1, n_charts), 3), dtype=np.float32)
    for i in range(len(colors)):
        h = (i * 0.618033988749895) % 1.0
        s = 0.55 + 0.20 * float(rng.random())
        v = 0.65 + 0.25 * float(rng.random())
        k = int(h * 6.0)
        f = h * 6.0 - k
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        r, g, b = (
            (v, t, p),
            (q, v, p),
            (p, v, t),
            (p, q, v),
            (t, p, v),
            (v, p, q),
        )[k % 6]
        colors[i] = (r, g, b)
    return colors


def _draw_line(
    panel: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[float, float, float],
    alpha: float = 0.85,
) -> None:
    size = panel.shape[0]
    dx = x1 - x0
    dy = y1 - y0
    steps = int(max(abs(dx), abs(dy))) + 1
    if steps <= 0:
        return
    steps = min(steps, size * 2)
    ts = np.linspace(0.0, 1.0, steps)
    xs = np.round(x0 + dx * ts).astype(np.int32)
    ys = np.round(y0 + dy * ts).astype(np.int32)
    valid = (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size)
    xs = xs[valid]
    ys = ys[valid]
    if len(xs) == 0:
        return
    col = np.array(color, dtype=np.float32)
    panel[ys, xs, :3] = panel[ys, xs, :3] * (1.0 - alpha) + col * alpha


def _render_uv_panel(
    positions: np.ndarray,
    faces_v: np.ndarray,
    tri_uvs: np.ndarray,
    chart_ids: np.ndarray,
    seam_edges: set[tuple[int, int]],
    size: int = 1024,
) -> np.ndarray:
    panel = np.zeros((size, size, 4), dtype=np.float32)
    panel[:, :, :3] = (0.07, 0.075, 0.09)
    panel[:, :, 3] = 1.0

    # Subtle 8x8 UV tile grid
    step = size // 8
    for g in range(0, size, step):
        panel[g, :, :3] = (0.14, 0.15, 0.18)
        panel[:, g, :3] = (0.14, 0.15, 0.18)
    panel[0, :, :3] = (0.28, 0.30, 0.36)
    panel[-1, :, :3] = (0.28, 0.30, 0.36)
    panel[:, 0, :3] = (0.28, 0.30, 0.36)
    panel[:, -1, :3] = (0.28, 0.30, 0.36)

    n_charts = int(chart_ids.max() + 1) if len(chart_ids) > 0 else 1
    palette = _chart_palette(n_charts)

    pts = tri_uvs * float(size - 1)
    for fi in range(len(tri_uvs)):
        x0, y0 = pts[fi, 0]
        x1, y1 = pts[fi, 1]
        x2, y2 = pts[fi, 2]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area2) <= 1e-6 or not np.isfinite(area2):
            continue
        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) / area2
        w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) / area2
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        sub = panel[min_y : max_y + 1, min_x : max_x + 1, :3]
        col = palette[int(chart_ids[fi])]
        sub[inside] = sub[inside] * 0.35 + col * 0.65

    # Draw UV edges (crisp wireframe + seam highlight)
    first_v = _first_vertex_at_each_place(positions)
    welded_faces = first_v[faces_v]
    for fi in range(len(tri_uvs)):
        fv = welded_faces[fi]
        p = pts[fi]
        for k in range(3):
            nk = (k + 1) % 3
            va, vb = int(fv[k]), int(fv[nk])
            ekey = (va, vb) if va <= vb else (vb, va)
            if ekey in seam_edges:
                _draw_line(panel, p[k, 0], p[k, 1], p[nk, 0], p[nk, 1], (1.0, 0.32, 0.22), 0.9)
            else:
                _draw_line(panel, p[k, 0], p[k, 1], p[nk, 0], p[nk, 1], (0.06, 0.07, 0.08), 0.45)

    return panel


def _save_side_by_side_png(
    out_path: Path, left_panel: np.ndarray, right_panel: np.ndarray
) -> None:
    h, w, _ = left_panel.shape
    gap = 8
    canvas = np.zeros((h, w * 2 + gap, 4), dtype=np.float32)
    canvas[:, :, 3] = 1.0
    canvas[:, :w] = left_panel
    canvas[:, w : w + gap, :3] = (0.35, 0.35, 0.40)
    canvas[:, w + gap :] = right_panel

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(
        name=out_path.stem, width=canvas.shape[1], height=canvas.shape[0], alpha=True
    )
    try:
        img.colorspace_settings.name = "sRGB"
        img.pixels.foreach_set(canvas.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _clone_uv_layer(mesh: bpy.types.Mesh, src_name: str, dst_name: str) -> None:
    src = mesh.uv_layers.get(src_name)
    if src is None:
        raise RuntimeError(f"Source UV layer '{src_name}' missing on {mesh.name}")
    if dst_name in mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[dst_name])
    dst = mesh.uv_layers.new(name=dst_name, do_init=False)
    buf = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    src.data.foreach_get("uv", buf)
    dst.data.foreach_set("uv", buf)


def run_eval() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blender_addon.register()
    results: dict[str, dict] = {}
    try:
        for name in TARGET_OBJECTS:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH":
                raise RuntimeError(f"Expected mesh object '{name}' in test_model.blend")

            mesh = obj.data
            orig_uv_name = mesh.uv_layers.active.name if mesh.uv_layers.active else mesh.uv_layers[0].name
            _clone_uv_layer(mesh, orig_uv_name, "UV_GroundTruth")

            if "UV_Foil" in mesh.uv_layers:
                mesh.uv_layers.remove(mesh.uv_layers["UV_Foil"])
            foil_layer = mesh.uv_layers.new(name="UV_Foil", do_init=False)
            mesh.uv_layers.active = foil_layer

            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            orig_poly_count = len(mesh.polygons)
            orig_quad_count = sum(1 for p in mesh.polygons if len(p.vertices) == 4)

            bpy.ops.object.mode_set(mode="EDIT")
            t0 = time.perf_counter()
            op_res = bpy.ops.uv.autouv_unwrap(
                resolution="1024",
                margin_px=4,
                fast_mode=False,
                respect_seams=False,
                mark_output_seams=False,
                straighten_strips=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            bpy.ops.object.mode_set(mode="OBJECT")
            assert op_res == {"FINISHED"}, f"{name}: uv.autouv_unwrap returned {op_res}"

            audit_gt = _check_quad_loop_consistency(obj, "UV_GroundTruth")
            audit_foil = _check_quad_loop_consistency(obj, "UV_Foil")
            assert audit_foil["poly_count"] == orig_poly_count, f"{name}: polygon count changed"
            assert audit_foil["quad_count"] == orig_quad_count, f"{name}: quad count changed"

            pos_gt, faces_gt, uvs_gt, _ = _extract_mesh_and_uv_buffers(obj, "UV_GroundTruth")
            pos_fl, faces_fl, uvs_fl, _ = _extract_mesh_and_uv_buffers(obj, "UV_Foil")

            gt_metrics, gt_charts, gt_seams = evaluate_uv_layer(pos_gt, faces_gt, uvs_gt)
            fl_metrics, fl_charts, fl_seams = evaluate_uv_layer(pos_fl, faces_fl, uvs_fl)
            fl_metrics["runtime_ms"] = elapsed_ms
            seam_match = _seam_match(fl_seams, gt_seams)

            left_panel = _render_uv_panel(pos_gt, faces_gt, uvs_gt, gt_charts, gt_seams, size=1024)
            right_panel = _render_uv_panel(pos_fl, faces_fl, uvs_fl, fl_charts, fl_seams, size=1024)
            png_path = OUT_DIR / f"{name}_compare.png"
            _save_side_by_side_png(png_path, left_panel, right_panel)

            results[name] = {
                "scale": [round(float(s), 4) for s in obj.scale],
                "verts": len(mesh.vertices),
                "polys": orig_poly_count,
                "quads": orig_quad_count,
                "tris": len(faces_fl),
                "pre_marked_seams": audit_gt["seams_marked"],
                "shared_loop_uv_mismatches": audit_foil["shared_loop_uv_mismatches"],
                "gt": gt_metrics,
                "foil": fl_metrics,
                "seam_match": seam_match,
                "compare_png": str(png_path),
            }

        # Print summary report
        print("\n=== PER-MESH UV EVALUATION (Left=UV_GroundTruth, Right=UV_Foil) ===")
        header = (
            "| Mesh | Variant | Charts | IntSeams | Turn° | >45°% | Seam F1 | Seam IoU | SD Mean | SD p95 | "
            "Ang Mean | Pack Area | Pack Cov | Flips | Overlap% | Time(ms) |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        print(header)
        print(sep)

        for name in TARGET_OBJECTS:
            r = results[name]
            gt = r["gt"]
            fl = r["foil"]
            sm = r["seam_match"]
            print(
                f"| {name} | GT | {gt['chart_count']} | {gt['interior_seam_edges']} | "
                f"{gt['seam_turn_mean_deg']:.1f} | {gt['seam_sharp_turn_pct']:.1f}% | 1.000 | 1.000 | "
                f"{gt['sym_dirichlet_mean']:.3f} | {gt['sym_dirichlet_p95']:.3f} | {gt['angle_dist_mean']:.3f} | "
                f"{gt['pack_area_sum']:.3f} | {gt['pack_coverage']:.3f} | {gt['flipped_tris']} | "
                f"{gt['overlap_pct']:.2f}% | - |"
            )
            print(
                f"| {name} | Foil | {fl['chart_count']} | {fl['interior_seam_edges']} | "
                f"{fl['seam_turn_mean_deg']:.1f} | {fl['seam_sharp_turn_pct']:.1f}% | {sm['f1']:.3f} | {sm['iou']:.3f} | "
                f"{fl['sym_dirichlet_mean']:.3f} | {fl['sym_dirichlet_p95']:.3f} | {fl['angle_dist_mean']:.3f} | "
                f"{fl['pack_area_sum']:.3f} | {fl['pack_coverage']:.3f} | {fl['flipped_tris']} | "
                f"{fl['overlap_pct']:.2f}% | {fl['runtime_ms']:.1f} |"
            )

        # Average row
        n = float(len(TARGET_OBJECTS))
        avg_gt = {
            k: sum(results[m]["gt"][k] for m in TARGET_OBJECTS) / n
            for k in (
                "chart_count",
                "interior_seam_edges",
                "seam_turn_mean_deg",
                "seam_sharp_turn_pct",
                "sym_dirichlet_mean",
                "sym_dirichlet_p95",
                "angle_dist_mean",
                "pack_area_sum",
                "pack_coverage",
                "flipped_tris",
                "overlap_pct",
            )
        }
        avg_fl = {
            k: sum(results[m]["foil"][k] for m in TARGET_OBJECTS) / n
            for k in (
                "chart_count",
                "interior_seam_edges",
                "seam_turn_mean_deg",
                "seam_sharp_turn_pct",
                "sym_dirichlet_mean",
                "sym_dirichlet_p95",
                "angle_dist_mean",
                "pack_area_sum",
                "pack_coverage",
                "flipped_tris",
                "overlap_pct",
                "runtime_ms",
            )
        }
        avg_sm = {
            k: sum(results[m]["seam_match"][k] for m in TARGET_OBJECTS) / n
            for k in ("f1", "iou")
        }
        print(
            f"| AVERAGE | GT | {avg_gt['chart_count']:.1f} | {avg_gt['interior_seam_edges']:.1f} | "
            f"{avg_gt['seam_turn_mean_deg']:.1f} | {avg_gt['seam_sharp_turn_pct']:.1f}% | 1.000 | 1.000 | "
            f"{avg_gt['sym_dirichlet_mean']:.3f} | {avg_gt['sym_dirichlet_p95']:.3f} | {avg_gt['angle_dist_mean']:.3f} | "
            f"{avg_gt['pack_area_sum']:.3f} | {avg_gt['pack_coverage']:.3f} | {avg_gt['flipped_tris']:.1f} | "
            f"{avg_gt['overlap_pct']:.2f}% | - |"
        )
        print(
            f"| AVERAGE | Foil | {avg_fl['chart_count']:.1f} | {avg_fl['interior_seam_edges']:.1f} | "
            f"{avg_fl['seam_turn_mean_deg']:.1f} | {avg_fl['seam_sharp_turn_pct']:.1f}% | {avg_sm['f1']:.3f} | {avg_sm['iou']:.3f} | "
            f"{avg_fl['sym_dirichlet_mean']:.3f} | {avg_fl['sym_dirichlet_p95']:.3f} | {avg_fl['angle_dist_mean']:.3f} | "
            f"{avg_fl['pack_area_sum']:.3f} | {avg_fl['pack_coverage']:.3f} | {avg_fl['flipped_tris']:.1f} | "
            f"{avg_fl['overlap_pct']:.2f}% | {avg_fl['runtime_ms']:.1f} |"
        )

        print("\n=== BRIDGE / ADDON AUDIT ===")
        for name in TARGET_OBJECTS:
            r = results[name]
            print(
                f"{name}: scale={r['scale']}, quads={r['quads']}/{r['polys']}, tris={r['tris']}, "
                f"pre_marked_seams={r['pre_marked_seams']}, shared_loop_uv_mismatches={r['shared_loop_uv_mismatches']}, "
                f"abs_flipped_tris={r['foil']['abs_flipped_tris']}"
            )

        out_json = OUT_DIR / "latest_metrics.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved metrics to {out_json}")
    finally:
        blender_addon.unregister()


if __name__ == "__main__":
    run_eval()
