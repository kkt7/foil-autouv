from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import json
import math
from typing import Optional

import blf
import bmesh
import bpy
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from . import foil_bridge, operators, seam_paint

_PICKER_MAT_NAME = "AutoUV_Picker_Mat"
_PICKER_COLOR_ATTR = "AutoUV_Picker_Color"
_PICKER_BACKUP_PROP = "_autouv_picker_backup"
_UV_EPS = 1e-4

_NAV_EVENTS = {
    "MIDDLEMOUSE",
    "WHEELUPMOUSE",
    "WHEELDOWNMOUSE",
    "WHEELINMOUSE",
    "WHEELOUTMOUSE",
    "TRACKPADPAN",
    "TRACKPADZOOM",
    "MOUSEROTATE",
    "NUMPAD_0",
    "NUMPAD_1",
    "NUMPAD_2",
    "NUMPAD_3",
    "NUMPAD_4",
    "NUMPAD_5",
    "NUMPAD_6",
    "NUMPAD_7",
    "NUMPAD_8",
    "NUMPAD_9",
    "NUMPAD_PERIOD",
}


@dataclass
class _PickerSession:
    obj_name: str
    prev_mode: str = "OBJECT"
    orig_mats: list[str] = field(default_factory=list)
    orig_mat_indices: list[int] = field(default_factory=list)
    orig_active_color: str = ""
    orig_shading: dict[int, tuple[str, str]] = field(default_factory=dict)
    islands: list[list[int]] = field(default_factory=list)
    face_to_island: dict[int, int] = field(default_factory=dict)
    picked_islands: set[int] = field(default_factory=set)
    hidden_islands: set[int] = field(default_factory=set)
    hovered_island: int = -1
    bvh: Optional[BVHTree] = None
    bvh_poly_map: list[int] = field(default_factory=list)
    island_colors: list[tuple[float, float, float, float]] = field(default_factory=list)
    island_tri_coords: list[list[tuple[float, float, float]]] = field(default_factory=list)
    island_bnd_coords: list[list[tuple[float, float, float]]] = field(default_factory=list)
    island_poly_data: list[list[tuple[Vector, Vector]]] = field(default_factory=list)
    outline_coords: list[tuple[float, float, float]] = field(default_factory=list)
    hud_buttons: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    circle_radius: float = 65.0
    circle_stroking: bool = False
    circle_subtract: bool = False
    mouse_reg: tuple[float, float] = (0.0, 0.0)
    drag_active: bool = False
    drag_kind: str = ""
    drag_button: str = "LEFTMOUSE"
    drag_subtract: bool = False
    drag_ctrl_rmb: bool = False
    drag_start: tuple[float, float] = (0.0, 0.0)
    drag_cur: tuple[float, float] = (0.0, 0.0)
    lasso_pts: list[tuple[float, float]] = field(default_factory=list)
    one_shot_select: bool = False
    area_ptr: int = 0
    draw_view_handle: object = None
    draw_px_handle: object = None
    finish_requested: bool = False


_SESSION: Optional[_PickerSession] = None


def is_picker_active() -> bool:
    return _SESSION is not None and not _SESSION.finish_requested


def get_picker_summary() -> dict[str, int]:
    if _SESSION is None:
        return {"picked_islands": 0, "picked_faces": 0, "total_islands": 0, "hidden_islands": 0}
    picked_faces = sum(
        len(_SESSION.islands[iid])
        for iid in _SESSION.picked_islands
        if 0 <= iid < len(_SESSION.islands)
    )
    return {
        "picked_islands": len(_SESSION.picked_islands),
        "picked_faces": picked_faces,
        "total_islands": len(_SESSION.islands),
        "hidden_islands": len(_SESSION.hidden_islands),
    }


def _compute_bm_uv_islands(
    bm: bmesh.types.BMesh, uv_layer: Optional[bmesh.types.BMLayerItem]
) -> tuple[list[list[int]], dict[int, int]]:
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    n_faces = len(bm.faces)
    if n_faces == 0:
        return [], {}

    visited = [False] * n_faces
    islands: list[list[int]] = []
    face_to_island: dict[int, int] = {}

    for f in bm.faces:
        if visited[f.index]:
            continue
        visited[f.index] = True
        q = deque([f])
        comp: list[int] = []
        isl_idx = len(islands)
        while q:
            cur = q.popleft()
            comp.append(cur.index)
            face_to_island[cur.index] = isl_idx
            for e in cur.edges:
                if len(e.link_faces) != 2:
                    continue
                if uv_layer is not None and len(e.link_loops) == 2:
                    l0, l1 = e.link_loops[0], e.link_loops[1]
                    v0, v1 = e.verts[0], e.verts[1]
                    ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
                    ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
                    if v0 not in ua or v0 not in ub or v1 not in ua or v1 not in ub:
                        continue
                    if (ua[v0] - ub[v0]).length > _UV_EPS or (ua[v1] - ub[v1]).length > _UV_EPS:
                        continue
                elif e.seam:
                    continue

                nxt = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
                if not visited[nxt.index]:
                    visited[nxt.index] = True
                    q.append(nxt)
        islands.append(comp)

    return islands, face_to_island


def compute_mesh_uv_islands(mesh: bpy.types.Mesh) -> tuple[list[list[int]], dict[int, int]]:
    """Compute UV islands `(islands, face_to_island)` on a Blender Mesh without mutating it."""
    if len(mesh.polygons) == 0:
        return [], {}
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        uv_layer = bm.loops.layers.uv.active
        return _compute_bm_uv_islands(bm, uv_layer)
    finally:
        bm.free()


def _extract_picked_tris(bm: bmesh.types.BMesh, picked_set: set[int], return_vert_map: bool = False):
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()

    loop_tris = bm.calc_loop_triangles()
    tris = [t for t in loop_tris if t[0].face.index in picked_set]
    if not tris:
        return None

    vert_map: dict[int, int] = {}
    pos_list = []
    faces_list = []
    groups_list = []

    def _lv(v):
        idx = vert_map.get(v.index)
        if idx is None:
            idx = len(pos_list)
            vert_map[v.index] = idx
            pos_list.append((float(v.co[0]), float(v.co[1]), float(v.co[2])))
        return idx

    for l0, l1, l2 in tris:
        faces_list.append((_lv(l0.vert), _lv(l1.vert), _lv(l2.vert)))
        groups_list.append(l0.face.index)

    res = (
        tris,
        np.array(pos_list, dtype=np.float32),
        np.array(faces_list, dtype=np.uint32),
        np.array(groups_list, dtype=np.uint32),
    )
    return (*res, vert_map) if return_vert_map else res


def _largest_picked_island_center(
    bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem, picked_set: set[int]
) -> tuple[float, float]:
    """Find the UV bounding-box center of the largest contiguous UV island within `picked_set`."""
    all_islands, _f2i = _compute_bm_uv_islands(bm, uv_layer)
    bm.faces.ensure_lookup_table()
    best_area = -1.0
    best_center = (0.5, 0.5)

    for comp in all_islands:
        sub = [fi for fi in comp if fi in picked_set]
        if not sub:
            continue
        area = 0.0
        min_u, min_v = float("inf"), float("inf")
        max_u, max_v = float("-inf"), float("-inf")
        for fi in sub:
            f = bm.faces[fi]
            loops = f.loops
            if len(loops) >= 3:
                u0 = loops[0][uv_layer].uv
                for k in range(1, len(loops) - 1):
                    u1 = loops[k][uv_layer].uv
                    u2 = loops[k + 1][uv_layer].uv
                    area += 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y))
            for lp in loops:
                uv = lp[uv_layer].uv
                min_u, min_v = min(min_u, uv.x), min(min_v, uv.y)
                max_u, max_v = max(max_u, uv.x), max(max_v, uv.y)
        if area > best_area and min_u <= max_u:
            best_area = area
            best_center = (0.5 * (min_u + max_u), 0.5 * (min_v + max_v))

    return best_center


def _update_seams_on_picked_edges(
    bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem, picked_set: set[int]
) -> None:
    for edge in bm.edges:
        if not any(f.index in picked_set for f in edge.link_faces):
            continue
        if len(edge.link_loops) != 2:
            edge.seam = False
            continue
        l0, l1 = edge.link_loops[0], edge.link_loops[1]
        v0, v1 = edge.verts[0], edge.verts[1]
        ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
        ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
        if v0 not in ua or v0 not in ub or v1 not in ua or v1 not in ub:
            edge.seam = True
            continue
        split = (ua[v0] - ub[v0]).length > _UV_EPS or (ua[v1] - ub[v1]).length > _UV_EPS
        edge.seam = split


def join_uv_islands_on_mesh(
    obj: bpy.types.Object,
    picked_face_indices: set[int] | list[int],
    settings=None,
) -> dict:
    """Dissolve seams between picked faces/islands, unwrap as 1 island, preserve texel density anchored at largest island."""
    picked_set = {int(i) for i in picked_face_indices}
    if not picked_set:
        raise ValueError("No picked faces provided")

    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()
        islands_before_list, _ = _compute_bm_uv_islands(bm, uv_layer)
        islands_before = len(islands_before_list)

        anchor_center = _largest_picked_island_center(bm, uv_layer, picked_set)

        shared_seams_cleared = 0
        for edge in bm.edges:
            if len(edge.link_faces) == 2 and all(f.index in picked_set for f in edge.link_faces):
                if edge.seam:
                    shared_seams_cleared += 1
                edge.seam = False

        extracted = _extract_picked_tris(bm, picked_set, return_vert_map=True)
        if extracted is None:
            raise ValueError("Picked faces contain no valid geometry")
        tris, pos, faces, groups, vert_map = extracted
        wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)

        adv = operators.advanced_solver_kwargs(settings)
        adv["max_merge_stretch"] = max(float(adv.get("max_merge_stretch", 3.8)), 8.0)
        uvs, stats = foil_bridge.unwrap_with_stats(
            positions=pos,
            faces=faces,
            forced_seams=None,
            face_groups=groups,
            margin_px=int(getattr(settings, "margin_px", 4)) if settings is not None else 4,
            resolution=int(getattr(settings, "resolution", 1024)) if settings is not None else 1024,
            fast=bool(getattr(settings, "fast_mode", False)) if settings is not None else False,
            straighten_strips=bool(getattr(settings, "straighten_strips", True)) if settings is not None else True,
            axis_align_rects=bool(getattr(settings, "axis_align_rects", True)) if settings is not None else True,
            straighten_tolerance=float(getattr(settings, "straighten_tolerance", 3.5)) if settings is not None else 3.5,
            symmetry_x=False,
            udim_tiles=1,
            min_island_faces=0,
            target_islands=1,
            join_islands=1.0,
            seam_bias="FEWER_SEAMS",
            orient_uvs=bool(getattr(settings, "orient_uvs", False)) if settings is not None else False,
            stack_repeats=False,
            organic_mode=False,
            use_quad_loops=bool(getattr(settings, "use_quad_loops", True)) if settings is not None else True,
            edge_weight_pairs=wp,
            edge_weight_values=wv,
            **adv,
        )

        fitted = operators.fit_uvs_preserve_texel_density(
            uvs, tris, uv_layer, anchor_center=anchor_center, pad=0.005
        )
        operators._write_uvs(tris, fitted, uv_layer)
        _update_seams_on_picked_edges(bm, uv_layer, picked_set)

        islands_after_list, _ = _compute_bm_uv_islands(bm, uv_layer)
        islands_after = len(islands_after_list)

        if is_edit:
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        if not is_edit:
            bm.free()

    return {
        "islands_before": islands_before,
        "islands_after": islands_after,
        "shared_seams_cleared": shared_seams_cleared,
        "chart_count": int(stats["chart_count"]),
        "anchor_center": anchor_center,
    }


def reunwrap_uv_islands_on_mesh(
    obj: bpy.types.Object,
    picked_face_indices: set[int] | list[int],
    mode: str = "HARD_SURFACE",
    settings=None,
) -> dict:
    """Re-unwrap only the picked faces/islands using `ORGANIC` or `HARD_SURFACE` mode."""
    picked_set = {int(i) for i in picked_face_indices}
    if not picked_set:
        raise ValueError("No picked faces provided")

    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()
        anchor_center = _largest_picked_island_center(bm, uv_layer, picked_set)

        extracted = _extract_picked_tris(bm, picked_set, return_vert_map=True)
        if extracted is None:
            raise ValueError("Picked faces contain no valid geometry")
        tris, pos, faces, groups, vert_map = extracted
        wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)

        adv = operators.advanced_solver_kwargs(settings)
        organic = str(mode).upper() == "ORGANIC"
        uvs, stats = foil_bridge.unwrap_with_stats(
            positions=pos,
            faces=faces,
            forced_seams=None,
            face_groups=groups,
            margin_px=int(getattr(settings, "margin_px", 4)) if settings is not None else 4,
            resolution=int(getattr(settings, "resolution", 1024)) if settings is not None else 1024,
            fast=bool(getattr(settings, "fast_mode", False)) if settings is not None else False,
            straighten_strips=False if organic else (bool(getattr(settings, "straighten_strips", True)) if settings is not None else True),
            axis_align_rects=True if organic else (bool(getattr(settings, "axis_align_rects", True)) if settings is not None else True),
            straighten_tolerance=float(getattr(settings, "straighten_tolerance", 3.5)) if settings is not None else 3.5,
            symmetry_x=organic or (bool(getattr(settings, "symmetry_x", False)) if settings is not None else False),
            udim_tiles=1,
            min_island_faces=int(getattr(settings, "min_island_faces", 6)) if settings is not None else 6,
            target_islands=int(getattr(settings, "target_islands", 0)) if settings is not None else 0,
            join_islands=0.45 if organic else (float(getattr(settings, "join_islands", 0.30)) if settings is not None else 0.30),
            seam_bias="FEWER_SEAMS" if organic else "BALANCED",
            orient_uvs=bool(getattr(settings, "orient_uvs", False)) if settings is not None else False,
            stack_repeats=False,
            organic_mode=organic,
            use_quad_loops=True,
            edge_weight_pairs=wp,
            edge_weight_values=wv,
            **adv,
        )

        fitted = operators.fit_uvs_preserve_texel_density(
            uvs, tris, uv_layer, anchor_center=anchor_center, pad=0.005
        )
        operators._write_uvs(tris, fitted, uv_layer)
        _update_seams_on_picked_edges(bm, uv_layer, picked_set)

        islands_after_list, _ = _compute_bm_uv_islands(bm, uv_layer)
        if is_edit:
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        if not is_edit:
            bm.free()

    return {
        "islands_after": len(islands_after_list),
        "chart_count": int(stats["chart_count"]),
    }


def _partition_picked_by_island(
    bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem, picked_set: set[int]
) -> tuple[int, list[set[int]]]:
    all_islands, _ = _compute_bm_uv_islands(bm, uv_layer)
    groups: list[set[int]] = []
    for comp in all_islands:
        sub = {fi for fi in comp if fi in picked_set}
        if sub:
            groups.append(sub)
    return len(all_islands), groups


def _ensure_minimum_uv_split_separation(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    isl_faces: set[int],
    min_gap: float = 0.004,
) -> None:
    """Guarantee newly split sub-islands inside `isl_faces` have >= `min_gap` UV separation."""
    all_islands, f2i = _compute_bm_uv_islands(bm, uv_layer)
    # Collect distinct sub-islands intersecting `isl_faces`
    sub_ids = sorted({f2i[fi] for fi in isl_faces if fi in f2i})
    if len(sub_ids) < 2:
        return

    # Check minimum UV gap across edges between different sub-islands in `isl_faces`
    min_edge_gap = float("inf")
    for e in bm.edges:
        if len(e.link_loops) != 2 or len(e.link_faces) != 2:
            continue
        f0, f1 = e.link_faces[0].index, e.link_faces[1].index
        if f0 not in isl_faces or f1 not in isl_faces:
            continue
        if f2i.get(f0) == f2i.get(f1):
            continue
        l0, l1 = e.link_loops[0], e.link_loops[1]
        v0, v1 = e.verts[0], e.verts[1]
        ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
        ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
        if v0 in ua and v0 in ub and v1 in ua and v1 in ub:
            min_edge_gap = min(min_edge_gap, (ua[v0] - ub[v0]).length, (ua[v1] - ub[v1]).length)

    if min_edge_gap >= min_gap:
        return

    bm.faces.ensure_lookup_table()
    # Compute UV centroids & bounding boxes of each sub-island
    sub_centers: dict[int, tuple[float, float]] = {}
    all_pts = []
    for sid in sub_ids:
        pts = [tuple(lp[uv_layer].uv) for fi in all_islands[sid] if fi in isl_faces for lp in bm.faces[fi].loops]
        if pts:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            sub_centers[sid] = (cx, cy)
            all_pts.extend(pts)
    if not all_pts:
        return
    grp_cx = sum(p[0] for p in all_pts) / len(all_pts)
    grp_cy = sum(p[1] for p in all_pts) / len(all_pts)

    nudge = max(min_gap, 0.006)
    for idx, sid in enumerate(sub_ids):
        cx, cy = sub_centers.get(sid, (grp_cx, grp_cy))
        dx = cx - grp_cx
        dy = cy - grp_cy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            ang = (2.0 * math.pi * idx) / len(sub_ids)
            dx, dy = math.cos(ang), math.sin(ang)
        else:
            dx, dy = dx / dist, dy / dist

        fids = [fi for fi in all_islands[sid] if fi in isl_faces]
        pts = [lp[uv_layer].uv for fi in fids for lp in bm.faces[fi].loops]
        u_lo = min(p.x for p in pts)
        u_hi = max(p.x for p in pts)
        v_lo = min(p.y for p in pts)
        v_hi = max(p.y for p in pts)
        shift_x = min(max(dx * nudge, 0.005 - u_lo), 0.995 - u_hi)
        shift_y = min(max(dy * nudge, 0.005 - v_lo), 0.995 - v_hi)
        for p in pts:
            p.x = min(0.995, max(0.005, p.x + shift_x))
            p.y = min(0.995, max(0.005, p.y + shift_y))


def split_uv_islands_on_mesh(
    obj: bpy.types.Object,
    picked_face_indices: set[int] | list[int],
    split_count: int = 2,
    settings=None,
) -> dict:
    """Split each picked UV island into `split_count` pieces using Foil's best-split algorithm."""
    picked_set = {int(i) for i in picked_face_indices}
    if not picked_set:
        raise ValueError("No picked faces provided")
    split_n = max(2, int(split_count))

    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()

        islands_before, sub_groups = _partition_picked_by_island(bm, uv_layer, picked_set)
        adv = operators.advanced_solver_kwargs(settings)
        adv["coaxial_tube_merge"] = False

        for isl_faces in sub_groups:
            if len(isl_faces) < 2:
                continue
            anchor_center = _largest_picked_island_center(bm, uv_layer, isl_faces)
            extracted = _extract_picked_tris(bm, isl_faces, return_vert_map=True)
            if extracted is None:
                continue
            tris, pos, faces, groups, vert_map = extracted
            wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)
            # Use a generous packing margin on the 512 grid so scaled-down tiny islands keep clear UV seams.
            split_margin = max(24, int(getattr(settings, "margin_px", 24)) if settings is not None else 24)
            uvs, _stats = foil_bridge.unwrap_with_stats(
                positions=pos,
                faces=faces,
                forced_seams=None,
                face_groups=groups,
                margin_px=split_margin,
                resolution=512,
                fast=bool(getattr(settings, "fast_mode", False)) if settings is not None else False,
                straighten_strips=bool(getattr(settings, "straighten_strips", True)) if settings is not None else True,
                axis_align_rects=bool(getattr(settings, "axis_align_rects", True)) if settings is not None else True,
                straighten_tolerance=float(getattr(settings, "straighten_tolerance", 3.5)) if settings is not None else 3.5,
                symmetry_x=False,
                udim_tiles=1,
                min_island_faces=0,
                target_islands=split_n,
                join_islands=0.0,
                seam_bias="LESS_STRETCH",
                orient_uvs=bool(getattr(settings, "orient_uvs", False)) if settings is not None else False,
                stack_repeats=False,
                organic_mode=bool(getattr(settings, "organic_mode", False)) if settings is not None else False,
                use_quad_loops=bool(getattr(settings, "use_quad_loops", True)) if settings is not None else True,
                force_split_to_target=True,
                edge_weight_pairs=wp,
                edge_weight_values=wv,
                **adv,
            )
            fitted = operators.fit_uvs_preserve_texel_density(
                uvs, tris, uv_layer, anchor_center=anchor_center, pad=0.005
            )
            operators._write_uvs(tris, fitted, uv_layer)
            _ensure_minimum_uv_split_separation(bm, uv_layer, isl_faces, min_gap=0.004)
            _update_seams_on_picked_edges(bm, uv_layer, isl_faces)

        islands_after_list, _ = _compute_bm_uv_islands(bm, uv_layer)
        if is_edit:
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        if not is_edit:
            bm.free()

    return {
        "islands_before": islands_before,
        "islands_after": len(islands_after_list),
        "split_count": split_n,
    }


def straighten_uv_islands_on_mesh(
    obj: bpy.types.Object,
    picked_face_indices: set[int] | list[int],
    settings=None,
) -> dict:
    """Rectify each picked quad-dominant island in place using quad-grid/strip straightening."""
    picked_set = {int(i) for i in picked_face_indices}
    if not picked_set:
        raise ValueError("No picked faces provided")

    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()

        islands_before, sub_groups = _partition_picked_by_island(bm, uv_layer, picked_set)
        adv = operators.advanced_solver_kwargs(settings)

        for isl_faces in sub_groups:
            anchor_center = _largest_picked_island_center(bm, uv_layer, isl_faces)
            extracted = _extract_picked_tris(bm, isl_faces, return_vert_map=True)
            if extracted is None:
                continue
            tris, pos, faces, groups, vert_map = extracted
            wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)
            uvs, _stats = foil_bridge.unwrap_with_stats(
                positions=pos,
                faces=faces,
                forced_seams=None,
                face_groups=groups,
                margin_px=int(getattr(settings, "margin_px", 4)) if settings is not None else 4,
                resolution=int(getattr(settings, "resolution", 1024)) if settings is not None else 1024,
                fast=bool(getattr(settings, "fast_mode", False)) if settings is not None else False,
                straighten_strips=True,
                axis_align_rects=True,
                straighten_tolerance=float(getattr(settings, "straighten_tolerance", 6.0)) if settings is not None else 6.0,
                symmetry_x=False,
                udim_tiles=1,
                min_island_faces=0,
                target_islands=1,
                join_islands=1.0,
                seam_bias="FEWER_SEAMS",
                orient_uvs=bool(getattr(settings, "orient_uvs", False)) if settings is not None else False,
                stack_repeats=False,
                organic_mode=False,
                use_quad_loops=True,
                edge_weight_pairs=wp,
                edge_weight_values=wv,
                **adv,
            )
            fitted = operators.fit_uvs_preserve_texel_density(
                uvs, tris, uv_layer, anchor_center=anchor_center, pad=0.005
            )
            operators._write_uvs(tris, fitted, uv_layer)
            _update_seams_on_picked_edges(bm, uv_layer, isl_faces)

        islands_after_list, _ = _compute_bm_uv_islands(bm, uv_layer)
        if is_edit:
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        if not is_edit:
            bm.free()

    return {
        "islands_before": islands_before,
        "islands_after": len(islands_after_list),
        "straightened_islands": len(sub_groups),
    }


def find_bmesh_quad_loop_path(
    bm: bmesh.types.BMesh,
    v_start_idx: int,
    v_end_idx: int,
    allowed_faces: Optional[set[int]] = None,
) -> list[int]:
    """Find the shortest quad-loop-aligned edge path between `v_start_idx` and `v_end_idx`."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()

    if v_start_idx == v_end_idx:
        return []
    if not (0 <= v_start_idx < len(bm.verts) and 0 <= v_end_idx < len(bm.verts)):
        return []

    def _edge_allowed(e: bmesh.types.BMEdge) -> bool:
        if allowed_faces is None:
            return len(e.link_faces) > 0
        return any(f.index in allowed_faces for f in e.link_faces)

    # State: (cur_vert_idx, prev_edge_idx), prev_edge_idx = -1 at start
    dist: dict[tuple[int, int], float] = {(v_start_idx, -1): 0.0}
    parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    pq: list[tuple[float, int, int]] = [(0.0, v_start_idx, -1)]
    goal_state: Optional[tuple[int, int]] = None

    while pq:
        d_cur, vi, prev_ei = heapq.heappop(pq)
        state = (vi, prev_ei)
        if d_cur > dist.get(state, float("inf")) + 1e-12:
            continue
        if vi == v_end_idx:
            goal_state = state
            break

        v = bm.verts[vi]
        prev_e = bm.edges[prev_ei] if prev_ei >= 0 else None
        prev_faces = set(prev_e.link_faces) if prev_e is not None else None
        is_val4 = len(v.link_edges) == 4 and len(v.link_faces) == 4

        d_in = None
        if prev_e is not None:
            pv = prev_e.other_vert(v)
            dv = v.co - pv.co
            if dv.length > 1e-8:
                d_in = dv.normalized()

        for e in v.link_edges:
            if e.index == prev_ei or not _edge_allowed(e):
                continue
            nv = e.other_vert(v)
            elen = max(float(e.calc_length()), 1e-6)

            if prev_e is None:
                step_cost = elen
            elif is_val4 and prev_faces is not None:
                # Opposite edge across a valence-4 vertex shares zero faces with prev_e
                shares_face = bool(prev_faces.intersection(e.link_faces))
                step_cost = elen * (3.5 if shares_face else 0.25)
            else:
                d_out_raw = nv.co - v.co
                if d_in is not None and d_out_raw.length > 1e-8:
                    turn = max(0.0, 1.0 - float(d_in.dot(d_out_raw.normalized())))
                    step_cost = elen * (0.6 + 2.5 * turn)
                else:
                    step_cost = elen

            nd = d_cur + step_cost
            nxt_state = (nv.index, e.index)
            if nd < dist.get(nxt_state, float("inf")) - 1e-12:
                dist[nxt_state] = nd
                parent[nxt_state] = (state, e.index)
                heapq.heappush(pq, (nd, nv.index, e.index))

    if goal_state is None:
        return []

    path: list[int] = []
    cur = goal_state
    while cur in parent:
        prev_state, ei = parent[cur]
        path.append(ei)
        cur = prev_state
    path.reverse()
    return path


def apply_two_point_loop_cut(
    obj: bpy.types.Object,
    v_start_idx: int,
    v_end_idx: int,
    settings=None,
) -> dict:
    """Cut along the shortest quad-loop path between two vertices, mark seams, and separate UVs."""
    mesh = obj.data
    is_edit = obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
    try:
        if not is_edit:
            bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()

        all_islands_before, f2i = _compute_bm_uv_islands(bm, uv_layer)
        islands_before = len(all_islands_before)

        path = find_bmesh_quad_loop_path(bm, int(v_start_idx), int(v_end_idx))
        if not path:
            raise ValueError("No valid edge loop path found between picked vertices")

        touched_islands: set[int] = set()
        for ei in path:
            e = bm.edges[ei]
            e.seam = True
            for f in e.link_faces:
                iid = f2i.get(f.index, -1)
                if iid >= 0:
                    touched_islands.add(iid)

        affected_faces: set[int] = set()
        for iid in touched_islands:
            affected_faces.update(all_islands_before[iid])
        if not affected_faces:
            for ei in path:
                affected_faces.update(f.index for f in bm.edges[ei].link_faces)

        anchor_center = _largest_picked_island_center(bm, uv_layer, affected_faces)
        extracted = _extract_picked_tris(bm, affected_faces, return_vert_map=True)
        if extracted is None:
            raise ValueError("Selected cut region contains no valid triangles")
        tris, pos, faces, groups, vert_map = extracted

        forced_pairs: list[tuple[int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for e in bm.edges:
            if not e.seam:
                continue
            i0 = vert_map.get(e.verts[0].index)
            i1 = vert_map.get(e.verts[1].index)
            if i0 is None or i1 is None or i0 == i1:
                continue
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key not in seen_pairs:
                seen_pairs.add(key)
                forced_pairs.append((i0, i1))
        forced_seams = np.array(forced_pairs, dtype=np.uint32) if forced_pairs else None
        wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)

        adv = operators.advanced_solver_kwargs(settings)
        adv["coaxial_tube_merge"] = False
        cut_margin = max(24, int(getattr(settings, "margin_px", 24)) if settings is not None else 24)

        uvs, _stats = foil_bridge.unwrap_with_stats(
            positions=pos,
            faces=faces,
            forced_seams=forced_seams,
            face_groups=groups,
            margin_px=cut_margin,
            resolution=512,
            fast=bool(getattr(settings, "fast_mode", False)) if settings is not None else False,
            straighten_strips=bool(getattr(settings, "straighten_strips", True)) if settings is not None else True,
            axis_align_rects=bool(getattr(settings, "axis_align_rects", True)) if settings is not None else True,
            straighten_tolerance=float(getattr(settings, "straighten_tolerance", 3.5)) if settings is not None else 3.5,
            symmetry_x=False,
            udim_tiles=1,
            min_island_faces=0,
            target_islands=0,
            join_islands=0.0,
            seam_bias="LESS_STRETCH",
            orient_uvs=bool(getattr(settings, "orient_uvs", False)) if settings is not None else False,
            stack_repeats=False,
            organic_mode=False,
            use_quad_loops=bool(getattr(settings, "use_quad_loops", True)) if settings is not None else True,
            edge_weight_pairs=wp,
            edge_weight_values=wv,
            **adv,
        )
        fitted = operators.fit_uvs_preserve_texel_density(
            uvs, tris, uv_layer, anchor_center=anchor_center, pad=0.005
        )
        operators._write_uvs(tris, fitted, uv_layer)
        _ensure_minimum_uv_split_separation(bm, uv_layer, affected_faces, min_gap=0.004)
        _update_seams_on_picked_edges(bm, uv_layer, affected_faces)

        all_islands_after, _ = _compute_bm_uv_islands(bm, uv_layer)
        if is_edit:
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        else:
            bm.to_mesh(mesh)
            mesh.update()
    finally:
        if not is_edit:
            bm.free()

    if _SESSION is not None and _SESSION.obj_name == obj.name:
        _SESSION.picked_islands.clear()
        _refresh_session_geometry(_SESSION, obj)

    return {
        "path_edges": len(path),
        "islands_before": islands_before,
        "islands_after": len(all_islands_after),
    }


# ---------------------------------------------------------------------------
# Viewport Visuals, Graph Coloring, Raycasting, Box/Circle/Lasso & GPU HUD
# ---------------------------------------------------------------------------

_VIVID_PALETTE: tuple[tuple[float, float, float, float], ...] = (
    (0.92, 0.22, 0.22, 1.0),  # Vivid Red
    (0.18, 0.52, 0.96, 1.0),  # Cobalt Blue
    (0.16, 0.78, 0.42, 1.0),  # Emerald Green
    (0.92, 0.24, 0.76, 1.0),  # Magenta
    (0.14, 0.80, 0.88, 1.0),  # Cyan
    (0.96, 0.74, 0.14, 1.0),  # Gold Yellow
    (0.58, 0.28, 0.94, 1.0),  # Violet
    (0.56, 0.86, 0.18, 1.0),  # Lime
    (0.96, 0.44, 0.20, 1.0),  # Coral Orange
    (0.12, 0.64, 0.58, 1.0),  # Deep Teal
    (0.96, 0.34, 0.52, 1.0),  # Hot Pink
    (0.32, 0.36, 0.94, 1.0),  # Indigo
)


def _hsv_to_rgba(h: float, s: float, v: float) -> tuple[float, float, float, float]:
    h = h % 1.0
    k = int(h * 6.0)
    f = h * 6.0 - k
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r, g, b = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[k % 6]
    return (r, g, b, 1.0)


def assign_island_graph_colors(
    bm: bmesh.types.BMesh,
    islands: list[list[int]],
    face_to_island: dict[int, int],
) -> list[tuple[float, float, float, float]]:
    """Assign high-saturation hues via greedy Welsh-Powell graph coloring so neighbors differ."""
    n = len(islands)
    if n == 0:
        return []

    adj: list[set[int]] = [set() for _ in range(n)]
    for e in bm.edges:
        if len(e.link_faces) == 2:
            i0 = face_to_island.get(e.link_faces[0].index, -1)
            i1 = face_to_island.get(e.link_faces[1].index, -1)
            if i0 >= 0 and i1 >= 0 and i0 != i1:
                adj[i0].add(i1)
                adj[i1].add(i0)

    order = sorted(range(n), key=lambda i: (-len(adj[i]), i))
    n_pal = len(_VIVID_PALETTE)
    color_idx = [-1] * n
    usage = [0] * n_pal

    for iid in order:
        used_nbr = {color_idx[nb] for nb in adj[iid] if color_idx[nb] >= 0}
        chosen = -1
        for c in range(n_pal):
            if c not in used_nbr:
                chosen = c
                break
        if chosen < 0:
            chosen = min(range(n_pal), key=lambda c: usage[c])
        color_idx[iid] = chosen
        usage[chosen] += 1

    return [_VIVID_PALETTE[c] for c in color_idx]


def point_in_box(pt: tuple[float, float], box_min: tuple[float, float], box_max: tuple[float, float]) -> bool:
    return box_min[0] <= pt[0] <= box_max[0] and box_min[1] <= pt[1] <= box_max[1]


def point_in_circle(pt: tuple[float, float], center: tuple[float, float], radius: float) -> bool:
    dx = float(pt[0]) - float(center[0])
    dy = float(pt[1]) - float(center[1])
    return dx * dx + dy * dy <= float(radius) * float(radius)


def apply_click_selection(picked_set: set[int], isl_id: int, shift: bool = False) -> set[int]:
    """Blender face-select click semantics at island level: LMB replaces / empty clears, Shift toggles."""
    if isl_id < 0:
        return set(picked_set) if shift else set()
    if shift:
        out = set(picked_set)
        if isl_id in out:
            out.remove(isl_id)
        else:
            out.add(isl_id)
        return out
    return {isl_id}


def apply_hide_action(
    picked_set: set[int],
    total_islands: int,
    hidden_set: set[int],
    action: str,
) -> tuple[set[int], set[int]]:
    """Apply `HIDE_SELECTED` (H), `HIDE_UNSELECTED` (Shift+H), or `REVEAL` (Alt+H)."""
    new_picked = set(picked_set)
    new_hidden = set(hidden_set)
    act = str(action).upper()
    if act == "HIDE_SELECTED":
        new_hidden.update(new_picked)
        new_picked.clear()
    elif act == "HIDE_UNSELECTED":
        visible = set(range(max(0, int(total_islands)))) - new_hidden
        new_hidden.update(visible - new_picked)
    elif act == "REVEAL":
        new_hidden.clear()
    return new_picked, new_hidden


def point_in_polygon_2d(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    if len(poly) < 3:
        return False
    x, y = float(pt[0]), float(pt[1])
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def apply_island_region_selection(
    picked_set: set[int],
    hit_islands: set[int],
    shift: bool = False,
    alt: bool = False,
    subtract: bool = False,
) -> set[int]:
    """Update `picked_set` after Box/Circle/Lasso selection (`subtract`/`Alt` removes, `Shift` adds, else replaces)."""
    if subtract or alt:
        return picked_set - hit_islands
    if shift:
        return picked_set | hit_islands
    return set(hit_islands)


def select_islands_in_2d_region(
    session: _PickerSession,
    obj: bpy.types.Object,
    win_region,
    rv3d,
    space,
    mode: str,
    box_bounds: Optional[tuple[float, float, float, float]] = None,
    lasso_pts: Optional[list[tuple[float, float]]] = None,
) -> set[int]:
    if win_region is None or rv3d is None or not session.island_poly_data:
        return set()

    use_xray = bool(getattr(getattr(space, "shading", None), "show_xray", False))
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted().transposed()
    is_persp = bool(getattr(rv3d, "is_perspective", True))
    view_pos_w = rv3d.view_matrix.inverted().translation
    view_fwd_w = (rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()

    if mode == "BOX":
        if box_bounds is None:
            return set()
        x0, y0, x1, y1 = box_bounds
        bmin = (min(x0, x1), min(y0, y1))
        bmax = (max(x0, x1), max(y0, y1))
    else:
        if not lasso_pts or len(lasso_pts) < 3:
            return set()

    hits: set[int] = set()
    for iid, poly_entries in enumerate(session.island_poly_data):
        if iid in session.hidden_islands:
            continue
        for cen_loc, nrm_loc in poly_entries:
            cen_w = mw @ cen_loc
            if not use_xray:
                nrm_w = nmat @ nrm_loc
                to_cam = (view_pos_w - cen_w) if is_persp else (-view_fwd_w)
                if nrm_w.dot(to_cam) <= 0.0:
                    continue
            p2 = view3d_utils.location_3d_to_region_2d(win_region, rv3d, cen_w)
            if p2 is None:
                continue
            pt = (float(p2.x), float(p2.y))
            inside = point_in_box(pt, bmin, bmax) if mode == "BOX" else point_in_polygon_2d(pt, lasso_pts)
            if inside:
                hits.add(iid)
                break
    return hits


def select_islands_in_circle(
    session: _PickerSession,
    obj: bpy.types.Object,
    win_region,
    rv3d,
    space,
    center_2d: tuple[float, float],
    radius_px: float,
) -> set[int]:
    if win_region is None or rv3d is None or not session.island_poly_data:
        return set()

    use_xray = bool(getattr(getattr(space, "shading", None), "show_xray", False))
    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted().transposed()
    is_persp = bool(getattr(rv3d, "is_perspective", True))
    view_pos_w = rv3d.view_matrix.inverted().translation
    view_fwd_w = (rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))).normalized()

    hits: set[int] = set()
    for iid, poly_entries in enumerate(session.island_poly_data):
        if iid in session.hidden_islands:
            continue
        for cen_loc, nrm_loc in poly_entries:
            cen_w = mw @ cen_loc
            if not use_xray:
                nrm_w = nmat @ nrm_loc
                to_cam = (view_pos_w - cen_w) if is_persp else (-view_fwd_w)
                if nrm_w.dot(to_cam) <= 0.0:
                    continue
            p2 = view3d_utils.location_3d_to_region_2d(win_region, rv3d, cen_w)
            if p2 is None:
                continue
            if point_in_circle((float(p2.x), float(p2.y)), center_2d, radius_px):
                hits.add(iid)
                break
    return hits


def _get_or_create_picker_material() -> bpy.types.Material:
    mat = bpy.data.materials.get(_PICKER_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(name=_PICKER_MAT_NAME)
    mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (540, 0)

    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    mix_shader.location = (320, 0)
    mix_shader.inputs[0].default_value = 0.80  # 80% shadeless emission, 20% subtle shading depth

    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.location = (90, -110)

    emission = nt.nodes.new("ShaderNodeEmission")
    emission.location = (90, 90)
    emission.inputs["Strength"].default_value = 1.0

    mix_node = nt.nodes.new("ShaderNodeMix")
    mix_node.location = (-130, 0)
    mix_node.data_type = "RGBA"
    mix_node.blend_type = "MULTIPLY"
    mix_node.inputs[0].default_value = 1.0

    rgba_in = [s for s in mix_node.inputs if s.type == "RGBA"]
    rgba_out = [s for s in mix_node.outputs if s.type == "RGBA"][0]

    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.location = (-380, 120)
    vcol.attribute_name = _PICKER_COLOR_ATTR

    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.location = (-380, -120)
    checker.inputs["Scale"].default_value = 16.0
    checker.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    checker.inputs["Color2"].default_value = (0.86, 0.88, 0.90, 1.0)

    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (-580, -120)

    nt.links.new(coord.outputs["UV"], checker.inputs["Vector"])
    nt.links.new(vcol.outputs["Color"], rgba_in[0])
    nt.links.new(checker.outputs["Color"], rgba_in[1])
    nt.links.new(rgba_out, diffuse.inputs["Color"])
    nt.links.new(rgba_out, emission.inputs["Color"])
    nt.links.new(diffuse.outputs["BSDF"], mix_shader.inputs[1])
    nt.links.new(emission.outputs["Emission"], mix_shader.inputs[2])

    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (320, -160)
    alpha_mix = nt.nodes.new("ShaderNodeMixShader")
    alpha_mix.location = (490, 0)
    nt.links.new(vcol.outputs["Alpha"], alpha_mix.inputs[0])
    nt.links.new(transparent.outputs["BSDF"], alpha_mix.inputs[1])
    nt.links.new(mix_shader.outputs["Shader"], alpha_mix.inputs[2])
    nt.links.new(alpha_mix.outputs["Shader"], out_node.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    return mat


def _refresh_picker_colors_and_outlines(session: _PickerSession, obj: bpy.types.Object) -> None:
    if obj.mode != "OBJECT":
        return
    mesh = obj.data
    if len(mesh.polygons) == 0 or len(mesh.loops) == 0:
        return

    n_loops = len(mesh.loops)
    loop_colors = np.zeros((n_loops, 4), dtype=np.float32)

    poly_loop_starts = np.empty(len(mesh.polygons), dtype=np.int32)
    poly_loop_totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_loop_starts)
    mesh.polygons.foreach_get("loop_total", poly_loop_totals)

    for isl_idx, face_list in enumerate(session.islands):
        if isl_idx < len(session.island_colors):
            col = session.island_colors[isl_idx]
        else:
            col = _VIVID_PALETTE[isl_idx % len(_VIVID_PALETTE)]
        alpha = 0.0 if isl_idx in session.hidden_islands else 1.0
        col_rgba = (col[0], col[1], col[2], alpha)
        for fi in face_list:
            s = int(poly_loop_starts[fi])
            t = int(poly_loop_totals[fi])
            loop_colors[s : s + t] = col_rgba

    attr = mesh.color_attributes.get(_PICKER_COLOR_ATTR)
    if attr is None or attr.domain != "CORNER" or attr.data_type != "BYTE_COLOR":
        if attr is not None:
            mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(name=_PICKER_COLOR_ATTR, type="BYTE_COLOR", domain="CORNER")
    if len(attr.data) != n_loops:
        return
    attr.data.foreach_set("color_srgb", loop_colors.ravel())
    mesh.color_attributes.active_color_name = _PICKER_COLOR_ATTR
    mesh.update()


def _rebuild_outline_coords(session: _PickerSession, _obj: bpy.types.Object) -> None:
    coords: list[tuple[float, float, float]] = []
    for iid in session.picked_islands:
        if iid in session.hidden_islands:
            continue
        if 0 <= iid < len(session.island_bnd_coords):
            coords.extend(session.island_bnd_coords[iid])
    session.outline_coords = coords


def _rebuild_picker_bvh(session: _PickerSession, obj: bpy.types.Object) -> None:
    mesh = obj.data
    verts = [v.co.copy() for v in mesh.vertices]
    tris: list[tuple[int, int, int]] = []
    poly_map: list[int] = []
    for p in mesh.polygons:
        iid = session.face_to_island.get(p.index, -1)
        if iid in session.hidden_islands:
            continue
        vidxs = p.vertices
        if len(vidxs) < 3:
            continue
        for k in range(1, len(vidxs) - 1):
            tris.append((int(vidxs[0]), int(vidxs[k]), int(vidxs[k + 1])))
            poly_map.append(p.index)
    session.bvh = BVHTree.FromPolygons(verts, tris) if tris else None
    session.bvh_poly_map = poly_map


def _raycast_visible_island(
    session: _PickerSession, obj: bpy.types.Object, win_region, rv3d, rx: float, ry: float
) -> int:
    if win_region is None or rv3d is None or session.bvh is None:
        return -1
    ray_o = view3d_utils.region_2d_to_origin_3d(win_region, rv3d, (rx, ry))
    ray_d = view3d_utils.region_2d_to_vector_3d(win_region, rv3d, (rx, ry))
    inv_mw = obj.matrix_world.inverted()
    o_loc = inv_mw @ ray_o
    d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
    _loc, _norm, tri_idx, _dist = session.bvh.ray_cast(o_loc, d_loc)
    if tri_idx is None or tri_idx < 0 or tri_idx >= len(session.bvh_poly_map):
        return -1
    poly_idx = session.bvh_poly_map[tri_idx]
    iid = session.face_to_island.get(poly_idx, -1)
    if iid in session.hidden_islands:
        return -1
    return iid


def _refresh_session_geometry(session: _PickerSession, obj: bpy.types.Object) -> None:
    mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys == 0:
        session.islands = []
        session.face_to_island = {}
        session.bvh = None
        session.bvh_poly_map = []
        session.island_colors = []
        session.island_tri_coords = []
        session.island_bnd_coords = []
        session.island_poly_data = []
        session.outline_coords = []
        return

    dims = obj.dimensions
    bbox_diag = max(float(Vector(dims).length), 1e-2)
    tri_offset = bbox_diag * 0.0008
    line_offset = bbox_diag * 0.0015

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.faces.index_update()
        bm.normal_update()

        uv_layer = bm.loops.layers.uv.active
        session.islands, session.face_to_island = _compute_bm_uv_islands(bm, uv_layer)
        session.picked_islands = {iid for iid in session.picked_islands if 0 <= iid < len(session.islands)}
        session.hidden_islands = {iid for iid in session.hidden_islands if 0 <= iid < len(session.islands)}
        if session.hovered_island >= len(session.islands) or session.hovered_island in session.hidden_islands:
            session.hovered_island = -1

        session.island_colors = assign_island_graph_colors(bm, session.islands, session.face_to_island)

        n_isl = len(session.islands)
        tri_lists: list[list[tuple[float, float, float]]] = [[] for _ in range(n_isl)]
        bnd_lists: list[list[tuple[float, float, float]]] = [[] for _ in range(n_isl)]
        poly_lists: list[list[tuple[Vector, Vector]]] = [[] for _ in range(n_isl)]

        for f in bm.faces:
            iid = session.face_to_island.get(f.index, -1)
            if iid < 0:
                continue
            poly_lists[iid].append((f.calc_center_median().copy(), f.normal.copy()))
            loops = f.loops
            if len(loops) >= 3:
                v0 = loops[0].vert
                n0 = v0.normal if v0.normal.length > 1e-6 else f.normal
                p0 = v0.co + n0 * tri_offset
                for k in range(1, len(loops) - 1):
                    v1 = loops[k].vert
                    v2 = loops[k + 1].vert
                    n1 = v1.normal if v1.normal.length > 1e-6 else f.normal
                    n2 = v2.normal if v2.normal.length > 1e-6 else f.normal
                    p1 = v1.co + n1 * tri_offset
                    p2 = v2.co + n2 * tri_offset
                    tri_lists[iid].append((p0.x, p0.y, p0.z))
                    tri_lists[iid].append((p1.x, p1.y, p1.z))
                    tri_lists[iid].append((p2.x, p2.y, p2.z))

        for e in bm.edges:
            if len(e.link_faces) == 1:
                f0 = e.link_faces[0]
                i0 = session.face_to_island.get(f0.index, -1)
                if i0 >= 0:
                    v0, v1 = e.verts[0], e.verts[1]
                    n0 = v0.normal if v0.normal.length > 1e-6 else f0.normal
                    n1 = v1.normal if v1.normal.length > 1e-6 else f0.normal
                    p0 = v0.co + n0 * line_offset
                    p1 = v1.co + n1 * line_offset
                    bnd_lists[i0].append((p0.x, p0.y, p0.z))
                    bnd_lists[i0].append((p1.x, p1.y, p1.z))
            elif len(e.link_faces) == 2:
                f0, f1 = e.link_faces[0], e.link_faces[1]
                i0 = session.face_to_island.get(f0.index, -1)
                i1 = session.face_to_island.get(f1.index, -1)
                if i0 != i1:
                    n_avg = f0.normal + f1.normal
                    fallback = n_avg.normalized() if n_avg.length > 1e-6 else f0.normal
                    v0, v1 = e.verts[0], e.verts[1]
                    n0 = v0.normal if v0.normal.length > 1e-6 else fallback
                    n1 = v1.normal if v1.normal.length > 1e-6 else fallback
                    p0 = v0.co + n0 * line_offset
                    p1 = v1.co + n1 * line_offset
                    seg0 = (p0.x, p0.y, p0.z)
                    seg1 = (p1.x, p1.y, p1.z)
                    if i0 >= 0:
                        bnd_lists[i0].append(seg0)
                        bnd_lists[i0].append(seg1)
                    if i1 >= 0:
                        bnd_lists[i1].append(seg0)
                        bnd_lists[i1].append(seg1)

        session.island_tri_coords = tri_lists
        session.island_bnd_coords = bnd_lists
        session.island_poly_data = poly_lists
    finally:
        bm.free()

    _rebuild_picker_bvh(session, obj)
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)


def _draw_view_cb() -> None:
    session = _SESSION
    if session is None or session.finish_requested:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != session.area_ptr:
        return
    region = ctx.region
    if region is None:
        return
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None:
        return

    picked_tris: list[tuple[float, float, float]] = []
    picked_lines: list[tuple[float, float, float]] = []
    for iid in session.picked_islands:
        if iid in session.hidden_islands:
            continue
        if 0 <= iid < len(session.island_tri_coords):
            picked_tris.extend(session.island_tri_coords[iid])
            picked_lines.extend(session.island_bnd_coords[iid])

    hov = session.hovered_island
    if hov in session.hidden_islands:
        hov = -1
    hov_tris = session.island_tri_coords[hov] if 0 <= hov < len(session.island_tri_coords) else []
    hov_lines = session.island_bnd_coords[hov] if 0 <= hov < len(session.island_bnd_coords) else []

    if not picked_tris and not picked_lines and not hov_tris and not hov_lines:
        return

    tri_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    try:
        line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        use_polyline = True
    except Exception:
        line_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        use_polyline = False

    gpu.matrix.push()
    gpu.matrix.multiply_matrix(obj.matrix_world)
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    try:
        if picked_tris:
            gpu.state.depth_mask_set(False)
            batch = batch_for_shader(tri_shader, "TRIS", {"pos": picked_tris})
            tri_shader.bind()
            tri_shader.uniform_float("color", (1.0, 0.65, 0.08, 0.28))
            batch.draw(tri_shader)
            gpu.state.depth_mask_set(True)

        if hov_tris:
            gpu.state.depth_mask_set(False)
            batch = batch_for_shader(tri_shader, "TRIS", {"pos": hov_tris})
            tri_shader.bind()
            tri_shader.uniform_float("color", (0.72, 0.97, 1.0, 0.36))
            batch.draw(tri_shader)
            gpu.state.depth_mask_set(True)

        if picked_lines:
            batch = batch_for_shader(line_shader, "LINES", {"pos": picked_lines})
            line_shader.bind()
            if use_polyline:
                line_shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
                line_shader.uniform_float("lineWidth", 4.5)
            line_shader.uniform_float("color", (1.0, 0.72, 0.06, 1.0))
            batch.draw(line_shader)

        if hov_lines:
            batch = batch_for_shader(line_shader, "LINES", {"pos": hov_lines})
            line_shader.bind()
            if use_polyline:
                line_shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
                line_shader.uniform_float("lineWidth", 4.2)
            line_shader.uniform_float("color", (0.90, 1.0, 1.0, 1.0))
            batch.draw(line_shader)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
        gpu.matrix.pop()


def _draw_rounded_box(shader, x: float, y: float, w: float, h: float, r: float, color) -> None:
    r = max(0.0, min(r, 0.5 * w, 0.5 * h))
    corners = [
        (x + w - r, y + r, -0.5 * math.pi, 0.0),
        (x + w - r, y + h - r, 0.0, 0.5 * math.pi),
        (x + r, y + h - r, 0.5 * math.pi, math.pi),
        (x + r, y + r, math.pi, 1.5 * math.pi),
    ]
    pts: list[tuple[float, float]] = []
    for cx, cy, a0, a1 in corners:
        for i in range(6):
            a = a0 + (a1 - a0) * (i / 5.0)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    tris = []
    p0 = pts[0]
    for i in range(1, len(pts) - 1):
        tris.extend((p0, pts[i], pts[i + 1]))
    batch = batch_for_shader(shader, "TRIS", {"pos": tris})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_dashed_2d_segments(
    shader, pts: list[tuple[float, float]], closed: bool, dash_px: float, gap_px: float, color
) -> None:
    if len(pts) < 2:
        return
    segs: list[tuple[float, float]] = []
    n = len(pts)
    limit = n if closed else n - 1
    period = max(2.0, dash_px + gap_px)
    for i in range(limit):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        elen = math.hypot(dx, dy)
        if elen < 1e-4:
            continue
        ux, uy = dx / elen, dy / elen
        d = 0.0
        while d < elen:
            d0 = d
            d1 = min(elen, d + dash_px)
            if d1 > d0 + 0.5:
                segs.append((ax + ux * d0, ay + uy * d0))
                segs.append((ax + ux * d1, ay + uy * d1))
            d += period
    if not segs:
        return
    batch = batch_for_shader(shader, "LINES", {"pos": segs})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_px_cb() -> None:
    session = _SESSION
    if session is None or session.finish_requested:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != session.area_ptr:
        return
    region = ctx.region
    if region is None:
        return

    scale = max(0.75, float(getattr(ctx.preferences.system, "ui_scale", 1.0)))
    settings = getattr(ctx.scene, "autouv_settings", None)
    sel_mode = str(getattr(settings, "picker_select_mode", "CLICK")) if settings else "CLICK"

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    # Draw active Box, Circle, or Lasso overlay
    if session.drag_active or sel_mode == "CIRCLE":
        gpu.state.blend_set("ALPHA")
        try:
            if session.drag_active and session.drag_kind == "BOX":
                x0, y0 = session.drag_start
                x1, y1 = session.drag_cur
                bx0, bx1 = min(x0, x1), max(x0, x1)
                by0, by1 = min(y0, y1), max(y0, y1)
                if bx1 - bx0 > 1.0 and by1 - by0 > 1.0:
                    fill_tris = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by0), (bx1, by1), (bx0, by1)]
                    f_batch = batch_for_shader(shader, "TRIS", {"pos": fill_tris})
                    shader.bind()
                    col_box = (1.0, 0.35, 0.25, 0.16) if session.drag_subtract else (0.28, 0.78, 1.0, 0.14)
                    shader.uniform_float("color", col_box)
                    f_batch.draw(shader)
                box_pts = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]
                _draw_dashed_2d_segments(shader, box_pts, True, 7.0 * scale, 4.0 * scale, (0.95, 0.98, 1.0, 0.95))
            elif session.drag_active and session.drag_kind == "LASSO" and len(session.lasso_pts) >= 2:
                _draw_dashed_2d_segments(
                    shader, session.lasso_pts, True, 7.0 * scale, 4.0 * scale, (0.95, 0.98, 1.0, 0.95)
                )
            elif sel_mode == "CIRCLE" and not session.drag_active:
                cx, cy = session.mouse_reg
                rad = float(session.circle_radius)
                segs = 44
                ring_pts = [
                    (cx + rad * math.cos(2.0 * math.pi * k / segs), cy + rad * math.sin(2.0 * math.pi * k / segs))
                    for k in range(segs)
                ]
                col_c = (1.0, 0.42, 0.28, 0.95) if session.circle_subtract else (0.42, 0.92, 1.0, 0.95)
                _draw_dashed_2d_segments(shader, ring_pts, True, 6.0 * scale, 3.0 * scale, col_c)
        finally:
            gpu.state.blend_set("NONE")

    n_picked = len(session.picked_islands)
    n_total = len(session.islands)
    n_hidden = len(session.hidden_islands)

    bar_h = 38.0 * scale
    btn_h = 26.0 * scale
    pad = 8.0 * scale
    gap = 4.0 * scale
    lbl_w = 114.0 * scale if n_hidden > 0 else 94.0 * scale
    m_click_w = 44.0 * scale
    m_box_w = 54.0 * scale
    m_circle_w = 62.0 * scale
    m_lasso_w = 54.0 * scale
    join_w = 64.0 * scale
    split_w = 64.0 * scale
    straight_w = 88.0 * scale
    done_w = 92.0 * scale
    bar_w = (
        pad * 2.0
        + lbl_w
        + m_click_w
        + m_box_w
        + m_circle_w
        + m_lasso_w
        + join_w
        + split_w
        + straight_w
        + done_w
        + gap * 8.0
    )

    bar_x = 0.5 * (region.width - bar_w)
    bar_y = 22.0 * scale
    btn_y = bar_y + 0.5 * (bar_h - btn_h)

    x_lbl = bar_x + pad
    x_click = x_lbl + lbl_w + gap
    x_box = x_click + m_click_w + gap
    x_circle = x_box + m_box_w + gap
    x_lasso = x_circle + m_circle_w + gap
    x_join = x_lasso + m_lasso_w + gap
    x_split = x_join + join_w + gap
    x_straight = x_split + split_w + gap
    x_done = x_straight + straight_w + gap

    session.hud_buttons = {
        "mode_click": (x_click, btn_y, m_click_w, btn_h),
        "mode_box": (x_box, btn_y, m_box_w, btn_h),
        "mode_circle": (x_circle, btn_y, m_circle_w, btn_h),
        "mode_lasso": (x_lasso, btn_y, m_lasso_w, btn_h),
        "join": (x_join, btn_y, join_w, btn_h),
        "split": (x_split, btn_y, split_w, btn_h),
        "straighten": (x_straight, btn_y, straight_w, btn_h),
        "done": (x_done, btn_y, done_w, btn_h),
    }

    gpu.state.blend_set("ALPHA")
    try:
        _draw_rounded_box(shader, bar_x + 2.0 * scale, bar_y - 3.0 * scale, bar_w, bar_h, 9.0 * scale, (0.0, 0.0, 0.0, 0.45))
        _draw_rounded_box(shader, bar_x, bar_y, bar_w, bar_h, 9.0 * scale, (0.118, 0.118, 0.133, 0.94))
        _draw_rounded_box(shader, x_click, btn_y, m_click_w, btn_h, 6.0 * scale, (0.28, 0.56, 0.85, 0.95) if sel_mode == "CLICK" else (0.22, 0.23, 0.27, 0.92))
        _draw_rounded_box(shader, x_box, btn_y, m_box_w, btn_h, 6.0 * scale, (0.28, 0.56, 0.85, 0.95) if sel_mode == "BOX" else (0.22, 0.23, 0.27, 0.92))
        _draw_rounded_box(shader, x_circle, btn_y, m_circle_w, btn_h, 6.0 * scale, (0.28, 0.56, 0.85, 0.95) if sel_mode == "CIRCLE" else (0.22, 0.23, 0.27, 0.92))
        _draw_rounded_box(shader, x_lasso, btn_y, m_lasso_w, btn_h, 6.0 * scale, (0.28, 0.56, 0.85, 0.95) if sel_mode == "LASSO" else (0.22, 0.23, 0.27, 0.92))
        _draw_rounded_box(shader, x_join, btn_y, join_w, btn_h, 6.0 * scale, (0.20, 0.52, 0.88, 0.95) if n_picked >= 2 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_split, btn_y, split_w, btn_h, 6.0 * scale, (0.65, 0.42, 0.20, 0.95) if n_picked >= 1 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_straight, btn_y, straight_w, btn_h, 6.0 * scale, (0.18, 0.55, 0.48, 0.95) if n_picked >= 1 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_done, btn_y, done_w, btn_h, 6.0 * scale, (0.58, 0.22, 0.22, 0.95))
    finally:
        gpu.state.blend_set("NONE")

    font_id = 0
    blf.size(font_id, int(11.0 * scale))
    blf.color(font_id, 0.94, 0.95, 0.98, 1.0)
    blf.position(font_id, x_lbl + 2.0 * scale, btn_y + 8.0 * scale, 0.0)
    lbl_text = f"Picked: {n_picked}/{n_total} (-{n_hidden})" if n_hidden > 0 else f"Picked: {n_picked}/{n_total}"
    blf.draw(font_id, lbl_text)

    for label, bx, bw, enabled in (
        ("Click", x_click, m_click_w, True),
        ("Box (B)", x_box, m_box_w, True),
        ("Circle (C)", x_circle, m_circle_w, True),
        ("Lasso", x_lasso, m_lasso_w, True),
        ("Join (J)", x_join, join_w, n_picked >= 2),
        ("Split (X)", x_split, split_w, n_picked >= 1),
        ("Straighten (T)", x_straight, straight_w, n_picked >= 1),
        ("Exit (Esc/RMB)", x_done, done_w, True),
    ):
        tw, _th = blf.dimensions(font_id, label)
        blf.color(font_id, *(1.0, 1.0, 1.0, 1.0) if enabled else (0.62, 0.64, 0.68, 1.0))
        blf.position(font_id, bx + 0.5 * (bw - tw), btn_y + 8.0 * scale, 0.0)
        blf.draw(font_id, label)

    blf.size(font_id, int(10.0 * scale))
    blf.color(font_id, 0.86, 0.90, 0.96, 0.88)
    hint = "LMB Select | Shift Toggle | A All | Alt+A Clear | Ctrl+I Invert | B Box | C Circle | Ctrl+RMB Lasso | H Hide | Alt+H Reveal"
    htw, _hth = blf.dimensions(font_id, hint)
    blf.position(font_id, max(8.0 * scale, 0.5 * (region.width - htw)), bar_y - 13.0 * scale, 0.0)
    blf.draw(font_id, hint)


def _cleanup_session(context: Optional[bpy.types.Context]) -> None:
    global _SESSION
    session = _SESSION
    if session is None:
        return
    _SESSION = None

    if session.draw_view_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(session.draw_view_handle, "VIEW")
        except Exception:
            pass
        session.draw_view_handle = None

    if session.draw_px_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(session.draw_px_handle, "WINDOW")
        except Exception:
            pass
        session.draw_px_handle = None

    obj = bpy.data.objects.get(session.obj_name)
    if obj is not None and obj.type == "MESH":
        if obj.mode != "OBJECT" and context is not None:
            try:
                context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

        if obj.mode == "OBJECT":
            mesh = obj.data
            mesh.materials.clear()
            for mname in session.orig_mats:
                mesh.materials.append(bpy.data.materials.get(mname) if mname else None)
            if len(session.orig_mat_indices) == len(mesh.polygons):
                mesh.polygons.foreach_set("material_index", session.orig_mat_indices)

            if session.orig_active_color and session.orig_active_color in mesh.color_attributes:
                mesh.color_attributes.active_color_name = session.orig_active_color
            picker_attr = mesh.color_attributes.get(_PICKER_COLOR_ATTR)
            if picker_attr is not None:
                mesh.color_attributes.remove(picker_attr)
            if _PICKER_BACKUP_PROP in obj:
                del obj[_PICKER_BACKUP_PROP]
            mesh.update()

    if context is not None and context.screen is not None:
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        saved = session.orig_shading.get(space.as_pointer())
                        if saved is not None:
                            space.shading.type = saved[0]
                            space.shading.color_type = saved[1]
                area.tag_redraw()

    pmat = bpy.data.materials.get(_PICKER_MAT_NAME)
    if pmat is not None and pmat.users == 0:
        bpy.data.materials.remove(pmat)

    if context is not None and obj is not None and session.prev_mode != "OBJECT":
        try:
            context.view_layer.objects.active = obj
            if obj.mode != session.prev_mode:
                bpy.ops.object.mode_set(mode=session.prev_mode)
        except Exception:
            pass


def _run_picker_join(context: bpy.types.Context) -> tuple[bool, str]:
    session = _SESSION
    if session is None:
        return False, "Island picker is not active"
    if len(session.picked_islands) < 2:
        return False, "Pick at least 2 islands to join"
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None or obj.type != "MESH":
        return False, "Target mesh missing"

    picked_faces: set[int] = set()
    for iid in session.picked_islands:
        if 0 <= iid < len(session.islands):
            picked_faces.update(session.islands[iid])
    if not picked_faces:
        return False, "Picked islands have no faces"

    settings = getattr(context.scene, "autouv_settings", None)
    stats = join_uv_islands_on_mesh(obj, picked_faces, settings=settings)

    sample_face = next(iter(picked_faces))
    _refresh_session_geometry(session, obj)
    merged_id = session.face_to_island.get(sample_face, -1)
    session.picked_islands = {merged_id} if merged_id >= 0 else set()
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)
    if context.area is not None:
        context.area.tag_redraw()
    return True, f"Joined into {stats['chart_count']} island ({stats['islands_before']} -> {stats['islands_after']} total)"


def _run_picker_unwrap(context: bpy.types.Context) -> tuple[bool, str]:
    session = _SESSION
    if session is None:
        return False, "Island picker is not active"
    if not session.picked_islands:
        return False, "Pick at least 1 island to re-unwrap"
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None or obj.type != "MESH":
        return False, "Target mesh missing"

    picked_faces: set[int] = set()
    for iid in session.picked_islands:
        if 0 <= iid < len(session.islands):
            picked_faces.update(session.islands[iid])

    settings = getattr(context.scene, "autouv_settings", None)
    mode = str(getattr(settings, "picker_unwrap_mode", "HARD_SURFACE")) if settings else "HARD_SURFACE"
    stats = reunwrap_uv_islands_on_mesh(obj, picked_faces, mode=mode, settings=settings)

    _refresh_session_geometry(session, obj)
    session.picked_islands = {
        session.face_to_island[fi]
        for fi in picked_faces
        if fi in session.face_to_island
    }
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)
    if context.area is not None:
        context.area.tag_redraw()
    return True, f"Re-unwrapped selection ({mode.title()}, {stats['islands_after']} total islands)"


def _run_picker_split(context: bpy.types.Context) -> tuple[bool, str]:
    session = _SESSION
    if session is None:
        return False, "Island picker is not active"
    if not session.picked_islands:
        return False, "Pick at least 1 island to split"
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None or obj.type != "MESH":
        return False, "Target mesh missing"

    picked_faces: set[int] = set()
    for iid in session.picked_islands:
        if 0 <= iid < len(session.islands):
            picked_faces.update(session.islands[iid])

    settings = getattr(context.scene, "autouv_settings", None)
    split_n = int(getattr(settings, "picker_split_count", 2)) if settings else 2
    stats = split_uv_islands_on_mesh(obj, picked_faces, split_count=split_n, settings=settings)

    _refresh_session_geometry(session, obj)
    # Clear picked selection so the newly split sub-islands immediately appear in distinct pastel colors.
    session.picked_islands.clear()
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)
    if context.area is not None:
        context.area.tag_redraw()
    return True, f"Split selection ({stats['islands_before']} -> {stats['islands_after']} total islands)"


def _run_picker_straighten(context: bpy.types.Context) -> tuple[bool, str]:
    session = _SESSION
    if session is None:
        return False, "Island picker is not active"
    if not session.picked_islands:
        return False, "Pick at least 1 island to straighten"
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None or obj.type != "MESH":
        return False, "Target mesh missing"

    picked_faces: set[int] = set()
    for iid in session.picked_islands:
        if 0 <= iid < len(session.islands):
            picked_faces.update(session.islands[iid])

    settings = getattr(context.scene, "autouv_settings", None)
    stats = straighten_uv_islands_on_mesh(obj, picked_faces, settings=settings)

    _refresh_session_geometry(session, obj)
    session.picked_islands = {
        session.face_to_island[fi]
        for fi in picked_faces
        if fi in session.face_to_island
    }
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)
    if context.area is not None:
        context.area.tag_redraw()
    return True, f"Straightened {stats['straightened_islands']} picked island(s)"


def _is_mouse_in_chrome_or_other_area(
    context: bpy.types.Context, area_ptr: int, mx: int, my: int
) -> bool:
    screen = getattr(context, "screen", None)
    if screen is None:
        return False
    for area in screen.areas:
        in_area = (
            area.x <= mx <= area.x + area.width
            and area.y <= my <= area.y + area.height
        )
        if not in_area:
            continue
        if area.as_pointer() != area_ptr:
            return True
        for r in area.regions:
            if r.type != "WINDOW" and r.width > 1 and r.height > 1:
                if r.x <= mx <= r.x + r.width and r.y <= my <= r.y + r.height:
                    return True
        return False
    return True


class AUTOUV_OT_pick_islands(bpy.types.Operator):
    bl_idname = "uv.autouv_pick_islands"
    bl_label = "Pick Islands On Model"
    bl_description = "Color-code UV islands on the 3D mesh and click islands to join or re-unwrap interactively"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        global _SESSION
        if _SESSION is not None:
            _cleanup_session(context)

        obj = context.active_object
        if obj is None or obj.type != "MESH":
            return {"CANCELLED"}
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run Pick Islands from the 3D Viewport")
            return {"CANCELLED"}

        prev_mode = obj.mode
        if prev_mode == "EDIT":
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            bpy.ops.object.mode_set(mode="OBJECT")
            obj.data.update()
        elif prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        mesh = obj.data
        if len(mesh.polygons) == 0:
            self.report({"WARNING"}, "Active mesh has no polygons")
            return {"CANCELLED"}

        if not mesh.uv_layers:
            bpy.ops.uv.autouv_unwrap()

        orig_mats = [m.name if m is not None else "" for m in mesh.materials]
        orig_indices = [0] * len(mesh.polygons)
        mesh.polygons.foreach_get("material_index", orig_indices)
        orig_active_color = mesh.color_attributes.active_color_name or ""

        orig_shading: dict[int, tuple[str, str]] = {}
        if context.screen is not None:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            orig_shading[space.as_pointer()] = (
                                space.shading.type,
                                space.shading.color_type,
                            )
                            space.shading.type = "MATERIAL"

        obj[_PICKER_BACKUP_PROP] = json.dumps({"mats": orig_mats, "indices": orig_indices})

        picker_mat = _get_or_create_picker_material()
        mesh.materials.clear()
        mesh.materials.append(picker_mat)
        mesh.polygons.foreach_set("material_index", [0] * len(mesh.polygons))

        session = _PickerSession(
            obj_name=obj.name,
            prev_mode=prev_mode,
            orig_mats=orig_mats,
            orig_mat_indices=orig_indices,
            orig_active_color=orig_active_color,
            orig_shading=orig_shading,
            area_ptr=context.area.as_pointer(),
        )
        _SESSION = session
        _refresh_session_geometry(session, obj)

        if not bpy.app.background:
            session.draw_view_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_view_cb, (), "WINDOW", "POST_VIEW"
            )
            session.draw_px_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_px_cb, (), "WINDOW", "POST_PIXEL"
            )

        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        self.report({"INFO"}, "Island Picker active: Click/Shift+Click islands, Esc/RMB when done")
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        session = _SESSION
        if session is None or session.finish_requested:
            _cleanup_session(context)
            return {"FINISHED"}

        obj = bpy.data.objects.get(session.obj_name)
        if obj is None:
            _cleanup_session(context)
            return {"FINISHED"}

        if event.type == "TAB" and event.value == "PRESS":
            session.prev_mode = "EDIT"
            _cleanup_session(context)
            return {"FINISHED"}

        if context.mode != "OBJECT" or obj.mode != "OBJECT":
            session.prev_mode = obj.mode
            _cleanup_session(context)
            return {"FINISHED"}

        area = context.area
        win_region = None
        if area is not None and area.type == "VIEW_3D":
            win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if win_region is not None:
            session.mouse_reg = (float(event.mouse_x - win_region.x), float(event.mouse_y - win_region.y))

        settings = getattr(context.scene, "autouv_settings", None)
        sel_mode = str(getattr(settings, "picker_select_mode", "CLICK")) if settings else "CLICK"

        # Finish or update active Box / Lasso drag even if cursor nears edges
        if session.drag_active and win_region is not None:
            rx, ry = session.mouse_reg
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS" and not session.drag_ctrl_rmb:
                session.drag_active = False
                session.drag_subtract = False
                session.lasso_pts.clear()
                if session.one_shot_select and settings is not None:
                    settings.picker_select_mode = "CLICK"
                    session.one_shot_select = False
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE":
                session.drag_cur = (rx, ry)
                if session.drag_kind == "LASSO":
                    if not session.lasso_pts or math.hypot(rx - session.lasso_pts[-1][0], ry - session.lasso_pts[-1][1]) >= 4.0:
                        session.lasso_pts.append((rx, ry))
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == session.drag_button and event.value == "RELEASE":
                session.drag_cur = (rx, ry)
                hit_islands = select_islands_in_2d_region(
                    session,
                    obj,
                    win_region,
                    context.region_data,
                    context.space_data,
                    session.drag_kind,
                    box_bounds=(session.drag_start[0], session.drag_start[1], session.drag_cur[0], session.drag_cur[1]),
                    lasso_pts=session.lasso_pts,
                )
                if session.drag_kind == "BOX":
                    sub = session.drag_subtract or bool(event.ctrl) or bool(event.alt)
                    add = bool(event.shift) and not sub
                else:
                    sub = bool(event.alt) or (bool(event.ctrl) and bool(event.shift))
                    add = bool(event.shift) and not sub
                session.picked_islands = apply_island_region_selection(
                    session.picked_islands,
                    hit_islands,
                    shift=add,
                    alt=bool(event.alt),
                    subtract=sub,
                )
                session.drag_active = False
                session.drag_subtract = False
                session.drag_ctrl_rmb = False
                session.lasso_pts.clear()
                if session.one_shot_select and settings is not None:
                    settings.picker_select_mode = "CLICK"
                    session.one_shot_select = False
                _rebuild_outline_coords(session, obj)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        # Active Circle stroke
        if session.circle_stroking and win_region is not None:
            rx, ry = session.mouse_reg
            if event.type == "MOUSEMOVE":
                hits = select_islands_in_circle(
                    session, obj, win_region, context.region_data, context.space_data, (rx, ry), session.circle_radius
                )
                session.picked_islands = apply_island_region_selection(
                    session.picked_islands,
                    hits,
                    shift=not session.circle_subtract,
                    subtract=session.circle_subtract,
                )
                _rebuild_outline_coords(session, obj)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"LEFTMOUSE", "MIDDLEMOUSE"} and event.value == "RELEASE":
                session.circle_stroking = False
                session.circle_subtract = False
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        if _is_mouse_in_chrome_or_other_area(context, session.area_ptr, event.mouse_x, event.mouse_y):
            if session.hovered_island != -1:
                session.hovered_island = -1
                if context.area is not None:
                    context.area.tag_redraw()
            return {"PASS_THROUGH"}

        # Circle Select active controls (wheel resize, MMB subtract, RMB/Esc exits Circle to Click mode)
        if sel_mode == "CIRCLE" and win_region is not None and context.region_data is not None:
            if event.type in {"WHEELUPMOUSE", "WHEELINMOUSE"} and event.value == "PRESS":
                session.circle_radius = min(260.0, session.circle_radius + 8.0)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"WHEELDOWNMOUSE", "WHEELOUTMOUSE"} and event.value == "PRESS":
                session.circle_radius = max(12.0, session.circle_radius - 8.0)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS" and not event.ctrl:
                if settings is not None:
                    settings.picker_select_mode = "CLICK"
                session.circle_stroking = False
                session.circle_subtract = False
                session.one_shot_select = False
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MIDDLEMOUSE" and event.value == "PRESS":
                rx, ry = session.mouse_reg
                session.circle_stroking = True
                session.circle_subtract = True
                hits = select_islands_in_circle(
                    session, obj, win_region, context.region_data, context.space_data, (rx, ry), session.circle_radius
                )
                session.picked_islands = apply_island_region_selection(
                    session.picked_islands, hits, shift=False, subtract=True
                )
                _rebuild_outline_coords(session, obj)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}

        # Box mode MMB subtract drag (before navigation passthrough)
        if sel_mode == "BOX" and event.type == "MIDDLEMOUSE" and event.value == "PRESS" and win_region is not None:
            rx, ry = session.mouse_reg
            if win_region.x <= event.mouse_x <= win_region.x + win_region.width and win_region.y <= event.mouse_y <= win_region.y + win_region.height:
                session.drag_active = True
                session.drag_kind = "BOX"
                session.drag_button = "MIDDLEMOUSE"
                session.drag_subtract = True
                session.drag_ctrl_rmb = False
                session.drag_start = (rx, ry)
                session.drag_cur = (rx, ry)
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}

        # Ctrl+RMB Lasso Select (Blender shortcut)
        if event.type == "RIGHTMOUSE" and event.value == "PRESS" and event.ctrl and win_region is not None:
            rx, ry = session.mouse_reg
            if win_region.x <= event.mouse_x <= win_region.x + win_region.width and win_region.y <= event.mouse_y <= win_region.y + win_region.height:
                session.one_shot_select = (sel_mode == "CLICK")
                session.drag_active = True
                session.drag_kind = "LASSO"
                session.drag_button = "RIGHTMOUSE"
                session.drag_subtract = False
                session.drag_ctrl_rmb = True
                session.drag_start = (rx, ry)
                session.drag_cur = (rx, ry)
                session.lasso_pts = [(rx, ry)]
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            if session.one_shot_select and sel_mode in {"BOX", "LASSO"} and settings is not None:
                settings.picker_select_mode = "CLICK"
                session.one_shot_select = False
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            _cleanup_session(context)
            return {"FINISHED"}

        if event.type in _NAV_EVENTS or (event.alt and event.type == "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}

        if event.type == "A" and event.value == "PRESS":
            if event.alt:
                session.picked_islands.clear()
            else:
                session.picked_islands = {
                    iid for iid in range(len(session.islands)) if iid not in session.hidden_islands
                }
            _rebuild_outline_coords(session, obj)
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "I" and event.value == "PRESS" and event.ctrl:
            visible = {iid for iid in range(len(session.islands)) if iid not in session.hidden_islands}
            session.picked_islands = visible - session.picked_islands
            _rebuild_outline_coords(session, obj)
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "H" and event.value == "PRESS":
            h_act = "HIDE_UNSELECTED" if event.shift else ("REVEAL" if event.alt else "HIDE_SELECTED")
            session.picked_islands, session.hidden_islands = apply_hide_action(
                session.picked_islands, len(session.islands), session.hidden_islands, h_act
            )
            if session.hovered_island in session.hidden_islands:
                session.hovered_island = -1
            _rebuild_picker_bvh(session, obj)
            _refresh_picker_colors_and_outlines(session, obj)
            _rebuild_outline_coords(session, obj)
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "B" and event.value == "PRESS" and settings is not None:
            session.one_shot_select = (settings.picker_select_mode == "CLICK")
            settings.picker_select_mode = "BOX"
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "C" and event.value == "PRESS" and settings is not None:
            session.one_shot_select = False
            settings.picker_select_mode = "CIRCLE"
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "L" and event.value == "PRESS" and settings is not None:
            session.one_shot_select = (settings.picker_select_mode == "CLICK")
            settings.picker_select_mode = "LASSO"
            if area is not None:
                area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "J" and event.value == "PRESS":
            _ok, msg = _run_picker_join(context)
            self.report({"INFO"}, msg)
            return {"RUNNING_MODAL"}
        if event.type == "X" and event.value == "PRESS":
            _ok, msg = _run_picker_split(context)
            self.report({"INFO"}, msg)
            return {"RUNNING_MODAL"}
        if event.type == "T" and event.value == "PRESS":
            _ok, msg = _run_picker_straighten(context)
            self.report({"INFO"}, msg)
            return {"RUNNING_MODAL"}
        if event.type == "U" and event.value == "PRESS":
            _ok, msg = _run_picker_unwrap(context)
            self.report({"INFO"}, msg)
            return {"RUNNING_MODAL"}

        if area is None or area.type != "VIEW_3D" or win_region is None or context.region_data is None:
            return {"PASS_THROUGH"}

        mx, my = event.mouse_x, event.mouse_y
        inside_window = (
            win_region.x <= mx <= win_region.x + win_region.width
            and win_region.y <= my <= win_region.y + win_region.height
        )
        if not inside_window:
            # Allow N-panel / header clicks to operate seamlessly
            return {"PASS_THROUGH"}

        rx = float(mx - win_region.x)
        ry = float(my - win_region.y)

        if event.type == "MOUSEMOVE":
            new_hover = _raycast_visible_island(session, obj, win_region, context.region_data, rx, ry)
            if new_hover != session.hovered_island:
                session.hovered_island = new_hover
                area.tag_redraw()
            elif sel_mode == "CIRCLE":
                area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            # Check HUD buttons first
            for action_key, (bx, by, bw, bh) in session.hud_buttons.items():
                if bx <= rx <= bx + bw and by <= ry <= by + bh:
                    if action_key == "mode_click" and settings is not None:
                        settings.picker_select_mode = "CLICK"
                        session.one_shot_select = False
                        area.tag_redraw()
                        return {"RUNNING_MODAL"}
                    if action_key == "mode_box" and settings is not None:
                        settings.picker_select_mode = "BOX"
                        session.one_shot_select = False
                        area.tag_redraw()
                        return {"RUNNING_MODAL"}
                    if action_key == "mode_circle" and settings is not None:
                        settings.picker_select_mode = "CIRCLE"
                        session.one_shot_select = False
                        area.tag_redraw()
                        return {"RUNNING_MODAL"}
                    if action_key == "mode_lasso" and settings is not None:
                        settings.picker_select_mode = "LASSO"
                        session.one_shot_select = False
                        area.tag_redraw()
                        return {"RUNNING_MODAL"}
                    if action_key == "done":
                        _cleanup_session(context)
                        return {"FINISHED"}
                    if action_key == "join":
                        _ok, msg = _run_picker_join(context)
                        self.report({"INFO"}, msg)
                        return {"RUNNING_MODAL"}
                    if action_key == "split":
                        _ok, msg = _run_picker_split(context)
                        self.report({"INFO"}, msg)
                        return {"RUNNING_MODAL"}
                    if action_key == "straighten":
                        _ok, msg = _run_picker_straighten(context)
                        self.report({"INFO"}, msg)
                        return {"RUNNING_MODAL"}
                    if action_key == "unwrap":
                        _ok, msg = _run_picker_unwrap(context)
                        self.report({"INFO"}, msg)
                        return {"RUNNING_MODAL"}

            if sel_mode == "CIRCLE":
                session.circle_stroking = True
                session.circle_subtract = bool(event.shift) or bool(event.alt)
                hits = select_islands_in_circle(
                    session, obj, win_region, context.region_data, context.space_data, (rx, ry), session.circle_radius
                )
                session.picked_islands = apply_island_region_selection(
                    session.picked_islands,
                    hits,
                    shift=not session.circle_subtract,
                    subtract=session.circle_subtract,
                )
                _rebuild_outline_coords(session, obj)
                area.tag_redraw()
                return {"RUNNING_MODAL"}

            if sel_mode in {"BOX", "LASSO"}:
                session.drag_active = True
                session.drag_kind = sel_mode
                session.drag_button = "LEFTMOUSE"
                session.drag_subtract = bool(event.ctrl) or bool(event.alt)
                session.drag_ctrl_rmb = False
                session.drag_start = (rx, ry)
                session.drag_cur = (rx, ry)
                session.lasso_pts = [(rx, ry)]
                area.tag_redraw()
                return {"RUNNING_MODAL"}

            isl_id = _raycast_visible_island(session, obj, win_region, context.region_data, rx, ry)
            session.picked_islands = apply_click_selection(
                session.picked_islands, isl_id, shift=bool(event.shift)
            )
            _rebuild_outline_coords(session, obj)
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}


class AUTOUV_OT_picker_join(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_join"
    bl_label = "Join Selected"
    bl_description = "Merge picked viewport UV islands into one seamless island"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active() and len(_SESSION.picked_islands) >= 2

    def execute(self, context: bpy.types.Context) -> set[str]:
        ok, msg = _run_picker_join(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class AUTOUV_OT_picker_unwrap(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_unwrap"
    bl_label = "Unwrap These Again"
    bl_description = "Re-unwrap only the picked UV islands using the selected picker solver mode"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active() and len(_SESSION.picked_islands) >= 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        ok, msg = _run_picker_unwrap(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class AUTOUV_OT_picker_clear(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_clear"
    bl_label = "Clear"
    bl_description = "Deselect all picked UV islands"

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active() and len(_SESSION.picked_islands) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _SESSION is not None:
            _SESSION.picked_islands.clear()
            obj = bpy.data.objects.get(_SESSION.obj_name)
            if obj is not None:
                _refresh_picker_colors_and_outlines(_SESSION, obj)
                _rebuild_outline_coords(_SESSION, obj)
            if context.area is not None:
                context.area.tag_redraw()
        return {"FINISHED"}


class AUTOUV_OT_picker_split(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_split"
    bl_label = "Split Selected"
    bl_description = "Cut each picked island into N pieces along Foil's lowest-visibility quad-loop seams"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active() and len(_SESSION.picked_islands) >= 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        ok, msg = _run_picker_split(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class AUTOUV_OT_picker_straighten(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_straighten"
    bl_label = "Straighten Selected"
    bl_description = "Rectify picked quad-dominant strips/grids into axis-aligned rectangles"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active() and len(_SESSION.picked_islands) >= 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        ok, msg = _run_picker_straighten(context)
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class AUTOUV_OT_picker_finish(bpy.types.Operator):
    bl_idname = "uv.autouv_picker_finish"
    bl_label = "Exit Pick Mode"
    bl_description = "Exit viewport island picking and restore original mesh materials and shading"

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        return is_picker_active()

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _SESSION is not None:
            _SESSION.finish_requested = True
        _cleanup_session(context)
        return {"FINISHED"}


_TPC_STATE: dict = {}


def _tpc_draw_view_cb() -> None:
    st = _TPC_STATE
    obj = bpy.data.objects.get(st.get("obj_name", ""))
    if obj is None or bpy.context.area is None or bpy.context.area.as_pointer() != st.get("area_ptr"):
        return
    region = bpy.context.region
    if region is None:
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    try:
        line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        use_polyline = True
    except Exception:
        line_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        use_polyline = False

    gpu.matrix.push()
    gpu.matrix.multiply_matrix(obj.matrix_world)
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    try:
        line_pts = st.get("preview_lines", [])
        if line_pts:
            batch = batch_for_shader(line_shader, "LINES", {"pos": line_pts})
            line_shader.bind()
            if use_polyline:
                line_shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
                line_shader.uniform_float("lineWidth", 4.0)
            line_shader.uniform_float("color", (0.20, 0.96, 0.90, 0.98))
            batch.draw(line_shader)

        v1_pt = st.get("v1_pos")
        if v1_pt is not None:
            gpu.state.point_size_set(11.0)
            batch_p1 = batch_for_shader(shader, "POINTS", {"pos": [v1_pt]})
            shader.bind()
            shader.uniform_float("color", (1.0, 0.72, 0.08, 1.0))
            batch_p1.draw(shader)

        hov_pt = st.get("hov_pos")
        if hov_pt is not None:
            gpu.state.point_size_set(9.0)
            batch_ph = batch_for_shader(shader, "POINTS", {"pos": [hov_pt]})
            shader.bind()
            shader.uniform_float("color", (0.35, 0.95, 1.0, 1.0))
            batch_ph.draw(shader)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
        gpu.matrix.pop()


def _tpc_draw_px_cb() -> None:
    st = _TPC_STATE
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != st.get("area_ptr"):
        return
    region = ctx.region
    if region is None:
        return
    scale = max(0.75, float(getattr(ctx.preferences.system, "ui_scale", 1.0)))
    font_id = 0
    blf.size(font_id, int(12.0 * scale))
    blf.color(font_id, 0.95, 0.98, 1.0, 0.96)
    msg = (
        "2-Point Loop Cut: Click Start Vertex (Esc/RMB Cancel)"
        if st.get("v1_idx") is None
        else "2-Point Loop Cut: Click End Vertex to Cut Along Preview Loop (Esc/RMB Cancel)"
    )
    blf.position(font_id, 18.0 * scale, 18.0 * scale, 0.0)
    blf.draw(font_id, msg)


def _cleanup_tpc(context: Optional[bpy.types.Context] = None) -> None:
    h_view = _TPC_STATE.pop("draw_view", None)
    if h_view is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h_view, "VIEW")
        except Exception:
            pass
    h_px = _TPC_STATE.pop("draw_px", None)
    if h_px is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h_px, "WINDOW")
        except Exception:
            pass
    bm = _TPC_STATE.pop("bm", None)
    if bm is not None:
        try:
            bm.free()
        except Exception:
            pass
    _TPC_STATE.clear()
    if context is not None and getattr(context, "area", None) is not None:
        context.area.tag_redraw()


class AUTOUV_OT_two_point_cut(bpy.types.Operator):
    bl_idname = "uv.autouv_two_point_cut"
    bl_label = "2-Point Loop Cut"
    bl_description = "Click two vertices on the mesh to slice along the shortest quad-loop seam path between them"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and len(obj.data.polygons) > 0

    def _snap_vertex(self, context, obj, win_region, rx, ry):
        bm = _TPC_STATE.get("bm")
        bvh = _TPC_STATE.get("bvh")
        if bm is None or bvh is None or context.region_data is None:
            return None, None
        ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
        ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
        inv_mw = obj.matrix_world.inverted()
        o_loc = inv_mw @ ray_o
        d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
        hit_loc, _norm, face_idx, _dist = bvh.ray_cast(o_loc, d_loc)
        if hit_loc is None or face_idx is None or face_idx < 0 or face_idx >= len(bm.faces):
            return None, None
        face = bm.faces[face_idx]
        best_v = min(face.verts, key=lambda v: (v.co - hit_loc).length_squared)
        off = _TPC_STATE.get("v_off", 0.002)
        nrm = best_v.normal if best_v.normal.length > 1e-6 else face.normal
        pos = best_v.co + nrm * off
        return best_v.index, (pos.x, pos.y, pos.z)

    def _update_preview_path(self, v2_idx: Optional[int]) -> None:
        st = _TPC_STATE
        v1_idx = st.get("v1_idx")
        if v1_idx is None or v2_idx is None or v1_idx == v2_idx:
            st["preview_lines"] = []
            st["last_pair"] = None
            return
        pair = (v1_idx, v2_idx)
        if st.get("last_pair") == pair:
            return
        bm = st.get("bm")
        if bm is None:
            return
        path = find_bmesh_quad_loop_path(bm, v1_idx, v2_idx)
        off = st.get("v_off", 0.002)
        lines: list[tuple[float, float, float]] = []
        for ei in path:
            e = bm.edges[ei]
            v0, v1 = e.verts[0], e.verts[1]
            p0 = v0.co + (v0.normal if v0.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))) * off
            p1 = v1.co + (v1.normal if v1.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))) * off
            lines.append((p0.x, p0.y, p0.z))
            lines.append((p1.x, p1.y, p1.z))
        st["preview_lines"] = lines
        st["last_pair"] = pair

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        obj = context.active_object
        if obj is None or obj.type != "MESH" or context.area is None or context.area.type != "VIEW_3D":
            return {"CANCELLED"}
        _cleanup_tpc(context)

        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data).copy()
        else:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        bm.normal_update()

        bbox_diag = max(float(Vector(obj.dimensions).length), 1e-2)
        _TPC_STATE.update({
            "obj_name": obj.name,
            "area_ptr": context.area.as_pointer(),
            "bm": bm,
            "bvh": BVHTree.FromBMesh(bm),
            "v_off": bbox_diag * 0.002,
            "v1_idx": None,
            "v1_pos": None,
            "hov_idx": None,
            "hov_pos": None,
            "preview_lines": [],
            "last_pair": None,
        })
        if not bpy.app.background:
            _TPC_STATE["draw_view"] = bpy.types.SpaceView3D.draw_handler_add(
                _tpc_draw_view_cb, (), "WINDOW", "POST_VIEW"
            )
            _TPC_STATE["draw_px"] = bpy.types.SpaceView3D.draw_handler_add(
                _tpc_draw_px_cb, (), "WINDOW", "POST_PIXEL"
            )
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        obj = bpy.data.objects.get(_TPC_STATE.get("obj_name", ""))
        area = context.area
        if obj is None or area is None or area.as_pointer() != _TPC_STATE.get("area_ptr"):
            _cleanup_tpc(context)
            return {"CANCELLED"}

        if _is_mouse_in_chrome_or_other_area(context, area.as_pointer(), event.mouse_x, event.mouse_y):
            return {"PASS_THROUGH"}
        if event.type in _NAV_EVENTS or (event.alt and event.type == "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            _cleanup_tpc(context)
            return {"CANCELLED"}

        win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if win_region is None or not (
            win_region.x <= event.mouse_x <= win_region.x + win_region.width
            and win_region.y <= event.mouse_y <= win_region.y + win_region.height
        ):
            return {"PASS_THROUGH"}

        rx = float(event.mouse_x - win_region.x)
        ry = float(event.mouse_y - win_region.y)

        if event.type == "MOUSEMOVE":
            vi, pos = self._snap_vertex(context, obj, win_region, rx, ry)
            _TPC_STATE["hov_idx"] = vi
            _TPC_STATE["hov_pos"] = pos
            self._update_preview_path(vi)
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            vi, pos = self._snap_vertex(context, obj, win_region, rx, ry)
            if vi is None:
                return {"RUNNING_MODAL"}
            if _TPC_STATE.get("v1_idx") is None:
                _TPC_STATE["v1_idx"] = vi
                _TPC_STATE["v1_pos"] = pos
                area.tag_redraw()
                return {"RUNNING_MODAL"}

            v1 = _TPC_STATE["v1_idx"]
            if vi == v1:
                return {"RUNNING_MODAL"}
            _cleanup_tpc(context)
            settings = getattr(context.scene, "autouv_settings", None)
            try:
                stats = apply_two_point_loop_cut(obj, v1, vi, settings=settings)
                self.report(
                    {"INFO"},
                    f"Loop Cut ({stats['path_edges']} edges): {stats['islands_before']} -> {stats['islands_after']} island(s)",
                )
            except Exception as exc:
                self.report({"WARNING"}, f"Loop Cut failed: {exc}")
                return {"CANCELLED"}
            area.tag_redraw()
            return {"FINISHED"}

        return {"RUNNING_MODAL"}


_CLASSES = (
    AUTOUV_OT_pick_islands,
    AUTOUV_OT_picker_join,
    AUTOUV_OT_picker_split,
    AUTOUV_OT_picker_straighten,
    AUTOUV_OT_picker_unwrap,
    AUTOUV_OT_picker_clear,
    AUTOUV_OT_picker_finish,
    AUTOUV_OT_two_point_cut,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    _cleanup_tpc(getattr(bpy, "context", None))
    if _SESSION is not None:
        _cleanup_session(getattr(bpy, "context", None))
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
