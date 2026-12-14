from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from typing import Optional

import blf
import bmesh
import bpy
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from . import foil_bridge, operators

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
    hovered_island: int = -1
    outline_coords: list[tuple[float, float, float]] = field(default_factory=list)
    hud_buttons: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    area_ptr: int = 0
    draw_view_handle: object = None
    draw_px_handle: object = None
    finish_requested: bool = False


_SESSION: Optional[_PickerSession] = None


def is_picker_active() -> bool:
    return _SESSION is not None and not _SESSION.finish_requested


def get_picker_summary() -> dict[str, int]:
    if _SESSION is None:
        return {"picked_islands": 0, "picked_faces": 0, "total_islands": 0}
    picked_faces = sum(
        len(_SESSION.islands[iid])
        for iid in _SESSION.picked_islands
        if 0 <= iid < len(_SESSION.islands)
    )
    return {
        "picked_islands": len(_SESSION.picked_islands),
        "picked_faces": picked_faces,
        "total_islands": len(_SESSION.islands),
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


def _extract_picked_tris(bm: bmesh.types.BMesh, picked_set: set[int]):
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

    return (
        tris,
        np.array(pos_list, dtype=np.float32),
        np.array(faces_list, dtype=np.uint32),
        np.array(groups_list, dtype=np.uint32),
    )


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

        extracted = _extract_picked_tris(bm, picked_set)
        if extracted is None:
            raise ValueError("Picked faces contain no valid geometry")
        tris, pos, faces, groups = extracted

        adv = operators.advanced_solver_kwargs(settings)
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

        extracted = _extract_picked_tris(bm, picked_set)
        if extracted is None:
            raise ValueError("Picked faces contain no valid geometry")
        tris, pos, faces, groups = extracted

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
            extracted = _extract_picked_tris(bm, isl_faces)
            if extracted is None:
                continue
            tris, pos, faces, groups = extracted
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
            extracted = _extract_picked_tris(bm, isl_faces)
            if extracted is None:
                continue
            tris, pos, faces, groups = extracted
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


# ---------------------------------------------------------------------------
# Viewport Visuals, Raycasting, & GPU HUD
# ---------------------------------------------------------------------------

def _hsv_to_rgba(h: float, s: float, v: float) -> tuple[float, float, float, float]:
    h = h % 1.0
    k = int(h * 6.0)
    f = h * 6.0 - k
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r, g, b = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[k % 6]
    return (r, g, b, 1.0)


def _get_or_create_picker_material() -> bpy.types.Material:
    mat = bpy.data.materials.get(_PICKER_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(name=_PICKER_MAT_NAME)
    mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (160, 0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85

    mix_node = nt.nodes.new("ShaderNodeMix")
    mix_node.location = (-80, 0)
    mix_node.data_type = "RGBA"
    mix_node.blend_type = "MULTIPLY"
    mix_node.inputs[0].default_value = 1.0  # Factor

    rgba_in = [s for s in mix_node.inputs if s.type == "RGBA"]
    rgba_out = [s for s in mix_node.outputs if s.type == "RGBA"][0]

    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.location = (-340, 120)
    vcol.attribute_name = _PICKER_COLOR_ATTR

    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.location = (-340, -120)
    checker.inputs["Scale"].default_value = 16.0
    checker.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    checker.inputs["Color2"].default_value = (0.83, 0.84, 0.87, 1.0)

    coord = nt.nodes.new("ShaderNodeTexCoord")
    coord.location = (-560, -120)

    nt.links.new(coord.outputs["UV"], checker.inputs["Vector"])
    nt.links.new(vcol.outputs["Color"], rgba_in[0])
    nt.links.new(checker.outputs["Color"], rgba_in[1])
    nt.links.new(rgba_out, bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def _refresh_picker_colors_and_outlines(session: _PickerSession, obj: bpy.types.Object) -> None:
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
        is_picked = isl_idx in session.picked_islands
        is_hovered = isl_idx == session.hovered_island
        if is_picked:
            col = (1.0, 0.72, 0.18, 1.0) if not is_hovered else (1.0, 0.86, 0.35, 1.0)
        else:
            hue = (isl_idx * 0.618033988749895) % 1.0
            sat = 0.56 if is_hovered else 0.45
            val = 0.98 if is_hovered else 0.84
            col = _hsv_to_rgba(hue, sat, val)
        for fi in face_list:
            s = int(poly_loop_starts[fi])
            t = int(poly_loop_totals[fi])
            loop_colors[s : s + t] = col

    attr = mesh.color_attributes.get(_PICKER_COLOR_ATTR)
    if attr is None or attr.domain != "CORNER" or attr.data_type != "BYTE_COLOR":
        if attr is not None:
            mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(name=_PICKER_COLOR_ATTR, type="BYTE_COLOR", domain="CORNER")
    attr.data.foreach_set("color_srgb", loop_colors.ravel())
    mesh.color_attributes.active_color_name = _PICKER_COLOR_ATTR
    mesh.update()


def _rebuild_outline_coords(session: _PickerSession, obj: bpy.types.Object) -> None:
    if not session.picked_islands:
        session.outline_coords = []
        return

    picked_faces: set[int] = set()
    for iid in session.picked_islands:
        if 0 <= iid < len(session.islands):
            picked_faces.update(_SESSION.islands[iid] if _SESSION else session.islands[iid])

    if not picked_faces:
        session.outline_coords = []
        return

    mesh = obj.data
    mw = obj.matrix_world
    coords: list[tuple[float, float, float]] = []
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        for e in bm.edges:
            if len(e.link_faces) == 1:
                f0 = e.link_faces[0].index
                is_bnd = f0 in picked_faces
            elif len(e.link_faces) == 2:
                f0, f1 = e.link_faces[0].index, e.link_faces[1].index
                in0 = f0 in picked_faces
                in1 = f1 in picked_faces
                is_bnd = (in0 != in1) or (
                    in0 and in1 and session.face_to_island.get(f0) != session.face_to_island.get(f1)
                )
            else:
                is_bnd = any(f.index in picked_faces for f in e.link_faces)
            if is_bnd:
                p0 = mw @ e.verts[0].co
                p1 = mw @ e.verts[1].co
                coords.append((p0.x, p0.y, p0.z))
                coords.append((p1.x, p1.y, p1.z))
    finally:
        bm.free()

    session.outline_coords = coords


def _refresh_session_geometry(session: _PickerSession, obj: bpy.types.Object) -> None:
    session.islands, session.face_to_island = compute_mesh_uv_islands(obj.data)
    session.picked_islands = {iid for iid in session.picked_islands if 0 <= iid < len(session.islands)}
    if session.hovered_island >= len(session.islands):
        session.hovered_island = -1
    _refresh_picker_colors_and_outlines(session, obj)
    _rebuild_outline_coords(session, obj)


def _draw_view_cb() -> None:
    session = _SESSION
    if session is None or not session.outline_coords:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != session.area_ptr:
        return

    region = ctx.region
    if region is None:
        return

    try:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        use_polyline = True
    except Exception:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        use_polyline = False

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    try:
        batch = batch_for_shader(shader, "LINES", {"pos": session.outline_coords})
        shader.bind()
        if use_polyline:
            shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
            shader.uniform_float("lineWidth", 3.0)
        shader.uniform_float("color", (1.0, 0.90, 0.25, 0.95))
        batch.draw(shader)
    finally:
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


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
    n_picked = len(session.picked_islands)
    n_total = len(session.islands)

    bar_h = 38.0 * scale
    btn_h = 26.0 * scale
    pad = 8.0 * scale
    gap = 6.0 * scale
    lbl_w = 104.0 * scale
    join_w = 82.0 * scale
    split_w = 82.0 * scale
    straight_w = 108.0 * scale
    done_w = 106.0 * scale
    bar_w = pad * 2.0 + lbl_w + join_w + split_w + straight_w + done_w + gap * 4.0

    bar_x = 0.5 * (region.width - bar_w)
    bar_y = 18.0 * scale
    btn_y = bar_y + 0.5 * (bar_h - btn_h)

    x_lbl = bar_x + pad
    x_join = x_lbl + lbl_w + gap
    x_split = x_join + join_w + gap
    x_straight = x_split + split_w + gap
    x_done = x_straight + straight_w + gap

    session.hud_buttons = {
        "join": (x_join, btn_y, join_w, btn_h),
        "split": (x_split, btn_y, split_w, btn_h),
        "straighten": (x_straight, btn_y, straight_w, btn_h),
        "done": (x_done, btn_y, done_w, btn_h),
    }

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    try:
        _draw_rounded_box(shader, bar_x + 2.0 * scale, bar_y - 3.0 * scale, bar_w, bar_h, 9.0 * scale, (0.0, 0.0, 0.0, 0.45))
        _draw_rounded_box(shader, bar_x, bar_y, bar_w, bar_h, 9.0 * scale, (0.118, 0.118, 0.133, 0.94))
        _draw_rounded_box(shader, x_join, btn_y, join_w, btn_h, 6.0 * scale, (0.20, 0.52, 0.88, 0.95) if n_picked >= 2 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_split, btn_y, split_w, btn_h, 6.0 * scale, (0.65, 0.42, 0.20, 0.95) if n_picked >= 1 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_straight, btn_y, straight_w, btn_h, 6.0 * scale, (0.18, 0.55, 0.48, 0.95) if n_picked >= 1 else (0.24, 0.25, 0.29, 0.9))
        _draw_rounded_box(shader, x_done, btn_y, done_w, btn_h, 6.0 * scale, (0.58, 0.22, 0.22, 0.95))
    finally:
        gpu.state.blend_set("NONE")

    font_id = 0
    blf.size(font_id, int(11.0 * scale))
    blf.color(font_id, 0.94, 0.95, 0.98, 1.0)
    blf.position(font_id, x_lbl + 4.0 * scale, btn_y + 8.0 * scale, 0.0)
    blf.draw(font_id, f"Picked: {n_picked} / {n_total}")

    for label, bx, bw, enabled in (
        ("Join (J)", x_join, join_w, n_picked >= 2),
        ("Split (X)", x_split, split_w, n_picked >= 1),
        ("Straighten (T)", x_straight, straight_w, n_picked >= 1),
        ("Exit (Esc/RMB)", x_done, done_w, True),
    ):
        tw, _th = blf.dimensions(font_id, label)
        blf.color(font_id, *(1.0, 1.0, 1.0, 1.0) if enabled else (0.62, 0.64, 0.68, 1.0))
        blf.position(font_id, bx + 0.5 * (bw - tw), btn_y + 8.0 * scale, 0.0)
        blf.draw(font_id, label)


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
        if prev_mode != "OBJECT":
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

        if _is_mouse_in_chrome_or_other_area(context, session.area_ptr, event.mouse_x, event.mouse_y):
            if session.hovered_island != -1:
                session.hovered_island = -1
                _refresh_picker_colors_and_outlines(session, obj)
                if context.area is not None:
                    context.area.tag_redraw()
            return {"PASS_THROUGH"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            _cleanup_session(context)
            return {"FINISHED"}

        if event.type in _NAV_EVENTS or event.alt:
            return {"PASS_THROUGH"}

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
        if event.type == "C" and event.value == "PRESS":
            session.picked_islands.clear()
            _refresh_picker_colors_and_outlines(session, obj)
            _rebuild_outline_coords(session, obj)
            if context.area is not None:
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        # Find the VIEW_3D WINDOW region matching the picker area
        win_region = None
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return {"PASS_THROUGH"}
        for r in area.regions:
            if r.type == "WINDOW":
                win_region = r
                break
        if win_region is None or context.region_data is None:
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
            ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
            ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
            inv_mw = obj.matrix_world.inverted()
            o_loc = inv_mw @ ray_o
            d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
            hit, _loc, _norm, poly_idx = obj.ray_cast(o_loc, d_loc)
            new_hover = session.face_to_island.get(poly_idx, -1) if hit else -1
            if new_hover != session.hovered_island:
                session.hovered_island = new_hover
                _refresh_picker_colors_and_outlines(session, obj)
                area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            # Check HUD buttons first
            for action_key, (bx, by, bw, bh) in session.hud_buttons.items():
                if bx <= rx <= bx + bw and by <= ry <= by + bh:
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

            ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
            ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
            inv_mw = obj.matrix_world.inverted()
            o_loc = inv_mw @ ray_o
            d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
            hit, _loc, _norm, poly_idx = obj.ray_cast(o_loc, d_loc)
            if hit:
                isl_id = session.face_to_island.get(poly_idx, -1)
                if isl_id >= 0:
                    if isl_id in session.picked_islands:
                        session.picked_islands.remove(isl_id)
                    else:
                        session.picked_islands.add(isl_id)
                    _refresh_picker_colors_and_outlines(session, obj)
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


_CLASSES = (
    AUTOUV_OT_pick_islands,
    AUTOUV_OT_picker_join,
    AUTOUV_OT_picker_split,
    AUTOUV_OT_picker_straighten,
    AUTOUV_OT_picker_unwrap,
    AUTOUV_OT_picker_clear,
    AUTOUV_OT_picker_finish,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    if _SESSION is not None:
        _cleanup_session(getattr(bpy, "context", None))
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
