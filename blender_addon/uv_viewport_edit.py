from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Optional

import blf
import bmesh
import bpy
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector
from mathutils.geometry import intersect_line_plane
import numpy as np

from . import checker, island_picker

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

_UV_EDIT_ACTIVE: bool = False
_AUTO_ENABLED_CHECKER: bool = False
_UV_EDIT_PREV_MODE: str = "OBJECT"
_UV_EDIT_OBJ_NAME: str = ""
_ACTIVE_KEYMAP_ITEMS: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []


def is_uv_edit_active() -> bool:
    return _UV_EDIT_ACTIVE


def get_active_uv_keymap_count() -> int:
    return len(_ACTIVE_KEYMAP_ITEMS)


def _install_uv_edit_keymaps() -> None:
    _remove_uv_edit_keymaps()
    wm = getattr(bpy.context, "window_manager", None)
    kc = wm.keyconfigs.addon if (wm is not None and wm.keyconfigs is not None) else None
    if kc is None:
        return

    specs = (
        ("Mesh", "EMPTY"),
        ("3D View", "VIEW_3D"),
    )
    keys = (
        ("G", "TRANSLATE"),
        ("R", "ROTATE"),
        ("S", "SCALE"),
    )
    for km_name, space_type in specs:
        km = kc.keymaps.get(km_name)
        if km is None:
            km = kc.keymaps.new(name=km_name, space_type=space_type, region_type="WINDOW")
        for key, mode in keys:
            kmi = km.keymap_items.new(
                AUTOUV_OT_viewport_transform.bl_idname,
                type=key,
                value="PRESS",
                head=True,
            )
            kmi.properties.mode = mode
            kmi.properties.axis_lock = "NONE"
            kmi.properties.release_confirm = False
            _ACTIVE_KEYMAP_ITEMS.append((km, kmi))


def _remove_uv_edit_keymaps() -> None:
    for km, kmi in list(_ACTIVE_KEYMAP_ITEMS):
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _ACTIVE_KEYMAP_ITEMS.clear()


# ---------------------------------------------------------------------------
# Island-Aware UV Vertex Node Graph
# ---------------------------------------------------------------------------

@dataclass
class UVNode:
    node_id: int
    vert_idx: int
    co_3d: np.ndarray
    uv: np.ndarray
    loop_indices: list[int] = field(default_factory=list)
    island_id: int = 0
    neighbors: list[tuple[int, float]] = field(default_factory=list)
    is_border: bool = False
    border_neighbors: list[int] = field(default_factory=list)


@dataclass
class UVGraph:
    nodes: list[UVNode]
    poly_nodes: list[list[int]]
    poly_island: np.ndarray
    positions_np: np.ndarray
    uvs_np: np.ndarray
    islands_np: np.ndarray
    is_border_np: np.ndarray
    loop_to_node: np.ndarray


def _build_node_graph_from_bm(bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem) -> UVGraph:
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()

    all_loops = []
    for f in bm.faces:
        for lp in f.loops:
            lp.index = len(all_loops)
            all_loops.append(lp)

    n_loops = len(all_loops)
    if n_loops == 0:
        return UVGraph(
            nodes=[],
            poly_nodes=[],
            poly_island=np.zeros((0,), dtype=np.int32),
            positions_np=np.zeros((0, 3), dtype=np.float32),
            uvs_np=np.zeros((0, 2), dtype=np.float32),
            islands_np=np.zeros((0,), dtype=np.int32),
            is_border_np=np.zeros((0,), dtype=bool),
            loop_to_node=np.zeros((0,), dtype=np.int32),
        )

    parent = list(range(n_loops))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    border_loops: set[int] = set()
    border_pairs: list[tuple[int, int]] = []

    for e in bm.edges:
        if len(e.link_loops) != 2:
            for lp in e.link_loops:
                border_loops.add(lp.index)
                border_loops.add(lp.link_loop_next.index)
                border_pairs.append((lp.index, lp.link_loop_next.index))
            continue

        l0, l1 = e.link_loops[0], e.link_loops[1]
        v0, v1 = e.verts[0], e.verts[1]
        map_a = {l0.vert.index: l0, l0.link_loop_next.vert.index: l0.link_loop_next}
        map_b = {l1.vert.index: l1, l1.link_loop_next.vert.index: l1.link_loop_next}
        if v0.index not in map_a or v0.index not in map_b or v1.index not in map_a or v1.index not in map_b:
            for lp in (l0, l1):
                border_loops.add(lp.index)
                border_loops.add(lp.link_loop_next.index)
                border_pairs.append((lp.index, lp.link_loop_next.index))
            continue

        la0, lb0 = map_a[v0.index], map_b[v0.index]
        la1, lb1 = map_a[v1.index], map_b[v1.index]
        d0 = (la0[uv_layer].uv - lb0[uv_layer].uv).length
        d1 = (la1[uv_layer].uv - lb1[uv_layer].uv).length
        if d0 <= _UV_EPS and d1 <= _UV_EPS:
            _union(la0.index, lb0.index)
            _union(la1.index, lb1.index)
        else:
            for lp_s, lp_e in ((la0, la1), (lb0, lb1)):
                border_loops.add(lp_s.index)
                border_loops.add(lp_e.index)
                border_pairs.append((lp_s.index, lp_e.index))

    root_to_nid: dict[int, int] = {}
    loop_to_node = np.empty(n_loops, dtype=np.int32)
    nodes: list[UVNode] = []

    for li, lp in enumerate(all_loops):
        r = _find(li)
        nid = root_to_nid.get(r)
        if nid is None:
            nid = len(nodes)
            root_to_nid[r] = nid
            uv = lp[uv_layer].uv
            nodes.append(
                UVNode(
                    node_id=nid,
                    vert_idx=lp.vert.index,
                    co_3d=np.array((lp.vert.co.x, lp.vert.co.y, lp.vert.co.z), dtype=np.float32),
                    uv=np.array((uv.x, uv.y), dtype=np.float32),
                    loop_indices=[li],
                )
            )
        else:
            nodes[nid].loop_indices.append(li)
        loop_to_node[li] = nid

    for li in border_loops:
        nodes[int(loop_to_node[li])].is_border = True

    poly_nodes: list[list[int]] = []
    nbr_maps: list[dict[int, float]] = [{} for _ in range(len(nodes))]
    for f in bm.faces:
        fl = f.loops
        p_nids = [int(loop_to_node[lp.index]) for lp in fl]
        poly_nodes.append(p_nids)
        n_f = len(fl)
        for i in range(n_f):
            na = p_nids[i]
            nb = p_nids[(i + 1) % n_f]
            if na != nb:
                elen = float((fl[i].vert.co - fl[(i + 1) % n_f].vert.co).length)
                elen = max(elen, 1e-6)
                if nb not in nbr_maps[na]:
                    nbr_maps[na][nb] = elen
                if na not in nbr_maps[nb]:
                    nbr_maps[nb][na] = elen

    for nid, n_map in enumerate(nbr_maps):
        nodes[nid].neighbors = list(n_map.items())

    bnd_sets: list[set[int]] = [set() for _ in range(len(nodes))]
    for la_i, lb_i in border_pairs:
        na, nb = int(loop_to_node[la_i]), int(loop_to_node[lb_i])
        if na != nb:
            bnd_sets[na].add(nb)
            bnd_sets[nb].add(na)
    for nid, bs in enumerate(bnd_sets):
        nodes[nid].border_neighbors = list(bs)

    visited = [False] * len(nodes)
    isl_id = 0
    for start in range(len(nodes)):
        if visited[start]:
            continue
        visited[start] = True
        q = deque([start])
        while q:
            cur = q.popleft()
            nodes[cur].island_id = isl_id
            for nb, _elen in nodes[cur].neighbors:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        isl_id += 1

    poly_island = np.array(
        [nodes[p[0]].island_id if p else 0 for p in poly_nodes],
        dtype=np.int32,
    )
    positions_np = np.vstack([n.co_3d for n in nodes]).astype(np.float32)
    uvs_np = np.vstack([n.uv for n in nodes]).astype(np.float32)
    islands_np = np.array([n.island_id for n in nodes], dtype=np.int32)
    is_border_np = np.array([n.is_border for n in nodes], dtype=bool)

    return UVGraph(
        nodes=nodes,
        poly_nodes=poly_nodes,
        poly_island=poly_island,
        positions_np=positions_np,
        uvs_np=uvs_np,
        islands_np=islands_np,
        is_border_np=is_border_np,
        loop_to_node=loop_to_node,
    )


def build_uv_node_graph(mesh: bpy.types.Mesh) -> UVGraph:
    """Build an island-aware UV node graph from a Blender Mesh."""
    if len(mesh.polygons) == 0 or not mesh.uv_layers:
        return UVGraph(
            nodes=[],
            poly_nodes=[],
            poly_island=np.zeros((0,), dtype=np.int32),
            positions_np=np.zeros((0, 3), dtype=np.float32),
            uvs_np=np.zeros((0, 2), dtype=np.float32),
            islands_np=np.zeros((0,), dtype=np.int32),
            is_border_np=np.zeros((0,), dtype=bool),
            loop_to_node=np.zeros((0,), dtype=np.int32),
        )
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        uv_layer = bm.loops.layers.uv.active
        return _build_node_graph_from_bm(bm, uv_layer)
    finally:
        bm.free()


def write_uv_nodes_to_mesh(mesh: bpy.types.Mesh, graph: UVGraph) -> None:
    """Write node UV array back cleanly to the mesh's active UV layer."""
    uv_layer = mesh.uv_layers.active
    if uv_layer is None or len(graph.loop_to_node) != len(mesh.loops):
        return
    flat = graph.uvs_np[graph.loop_to_node].astype(np.float32).ravel()
    uv_layer.data.foreach_set("uv", flat)
    mesh.update()


# ---------------------------------------------------------------------------
# 3D UV Sculpt Brushes (Headless-Testable Math + Modal Operator)
# ---------------------------------------------------------------------------

def _triangle_uv_jacobian(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
):
    """Return `(t1, t2, J_2x2)` mapping 3D tangent-plane deltas to `(du, dv)`."""
    e1 = p1.astype(np.float64) - p0.astype(np.float64)
    e2 = p2.astype(np.float64) - p0.astype(np.float64)
    n1 = float(np.linalg.norm(e1))
    if n1 < 1e-8:
        return None
    t1 = e1 / n1
    normal = np.cross(e1, e2)
    nn = float(np.linalg.norm(normal))
    if nn < 1e-10:
        return None
    normal = normal / nn
    t2 = np.cross(normal, t1)

    m00 = float(np.dot(e1, t1))
    m01 = float(np.dot(e2, t1))
    m10 = float(np.dot(e1, t2))
    m11 = float(np.dot(e2, t2))
    det = m00 * m11 - m01 * m10
    if abs(det) < 1e-10:
        return None

    inv_det = 1.0 / det
    m_inv = np.array([[m11 * inv_det, -m01 * inv_det], [-m10 * inv_det, m00 * inv_det]], dtype=np.float64)
    d_uv = np.array(
        [
            [float(u1[0] - u0[0]), float(u2[0] - u0[0])],
            [float(u1[1] - u0[1]), float(u2[1] - u0[1])],
        ],
        dtype=np.float64,
    )
    jac = d_uv @ m_inv
    if not np.isfinite(jac).all():
        return None
    return t1, t2, jac


def _poly_uv_jacobian(graph: UVGraph, poly_idx: int):
    p_nids = graph.poly_nodes[poly_idx]
    if len(p_nids) < 3:
        return None
    n0 = p_nids[0]
    p0 = graph.positions_np[n0]
    u0 = graph.uvs_np[n0]
    for k in range(1, len(p_nids) - 1):
        na, nb = p_nids[k], p_nids[k + 1]
        res = _triangle_uv_jacobian(
            p0,
            graph.positions_np[na],
            graph.positions_np[nb],
            u0,
            graph.uvs_np[na],
            graph.uvs_np[nb],
        )
        if res is not None:
            return res
    return None


def _hit_poly_barycentric_uv(graph: UVGraph, poly_idx: int, hit_pos_local: np.ndarray) -> np.ndarray:
    p_nids = graph.poly_nodes[poly_idx]
    if not p_nids:
        return np.array((0.5, 0.5), dtype=np.float32)
    pts = graph.positions_np[p_nids].astype(np.float64)
    uvs = graph.uvs_np[p_nids].astype(np.float64)
    dists = np.linalg.norm(pts - hit_pos_local[None, :].astype(np.float64), axis=1)
    if np.min(dists) < 1e-7:
        return uvs[int(np.argmin(dists))].astype(np.float32)
    w = 1.0 / np.maximum(dists, 1e-6)
    w /= np.sum(w)
    return (w @ uvs).astype(np.float32)


def _select_active_brush_nodes(
    graph: UVGraph,
    hit_pos_local: np.ndarray,
    hit_island: int,
    radius_3d: float,
    pin_borders: bool,
) -> tuple[np.ndarray, np.ndarray]:
    diffs = graph.positions_np - hit_pos_local[None, :].astype(np.float32)
    dists = np.linalg.norm(diffs, axis=1)
    mask = (graph.islands_np == hit_island) & (dists <= float(max(radius_3d, 1e-6)))
    if pin_borders:
        mask &= ~graph.is_border_np
    indices = np.nonzero(mask)[0]
    if len(indices) == 0:
        return indices, np.zeros((0,), dtype=np.float32)
    t = np.clip(1.0 - dists[indices] / float(max(radius_3d, 1e-6)), 0.0, 1.0)
    falloff = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return indices, falloff


def apply_uv_grab_stroke(
    mesh: bpy.types.Mesh,
    hit_pos_local,
    hit_normal_local,
    hit_poly_idx: int,
    delta_3d_local,
    radius_3d: float,
    strength: float,
    pin_borders: bool = True,
    graph: Optional[UVGraph] = None,
    commit: bool = True,
) -> int:
    """Slide UVs smoothly across the hit island using the hit polygon's 3D-to-UV Jacobian."""
    g = graph if graph is not None else build_uv_node_graph(mesh)
    if len(g.nodes) == 0 or not (0 <= hit_poly_idx < len(g.poly_nodes)):
        return 0

    jac_info = _poly_uv_jacobian(g, hit_poly_idx)
    if jac_info is None:
        return 0
    t1, t2, jac = jac_info

    d3 = np.asarray(delta_3d_local, dtype=np.float64)
    dt = np.array([float(np.dot(d3, t1)), float(np.dot(d3, t2))], dtype=np.float64)
    delta_uv = (jac @ dt).astype(np.float32)
    if not np.isfinite(delta_uv).all() or float(np.linalg.norm(delta_uv)) < 1e-8:
        return 0

    hit_p = np.asarray(hit_pos_local, dtype=np.float32)
    hit_island = int(g.poly_island[hit_poly_idx])
    indices, falloff = _select_active_brush_nodes(g, hit_p, hit_island, radius_3d, pin_borders)
    if len(indices) == 0:
        return 0

    weights = (falloff * float(np.clip(strength, 0.01, 1.0)))[:, None]
    g.uvs_np[indices] = g.uvs_np[indices] - weights * delta_uv[None, :]
    if commit:
        write_uv_nodes_to_mesh(mesh, g)
    return int(len(indices))


def apply_uv_relax_stroke(
    mesh: bpy.types.Mesh,
    hit_pos_local,
    hit_poly_idx: int,
    radius_3d: float,
    strength: float,
    pin_borders: bool = True,
    iterations: int = 3,
    graph: Optional[UVGraph] = None,
    commit: bool = True,
) -> int:
    """Iteratively relax UVs toward edge-length weighted neighbors inside the brush radius."""
    g = graph if graph is not None else build_uv_node_graph(mesh)
    if len(g.nodes) == 0 or not (0 <= hit_poly_idx < len(g.poly_nodes)):
        return 0

    hit_p = np.asarray(hit_pos_local, dtype=np.float32)
    hit_island = int(g.poly_island[hit_poly_idx])
    indices, falloff = _select_active_brush_nodes(g, hit_p, hit_island, radius_3d, pin_borders)
    if len(indices) == 0:
        return 0

    s_val = float(np.clip(strength, 0.01, 1.0))
    for _it in range(max(1, int(iterations))):
        snapshot = g.uvs_np.copy()
        for k, nid_np in enumerate(indices):
            nid = int(nid_np)
            node = g.nodes[nid]
            w_eff = float(falloff[k]) * s_val * 0.55
            if w_eff <= 1e-5:
                continue

            if node.is_border and not pin_borders and len(node.border_neighbors) >= 2:
                b0 = snapshot[node.border_neighbors[0]]
                b1 = snapshot[node.border_neighbors[1]]
                target = 0.5 * (b0 + b1)
            else:
                acc = np.zeros(2, dtype=np.float64)
                w_sum = 0.0
                for nbr_id, elen in node.neighbors:
                    wn = 1.0 / max(elen, 1e-4)
                    acc += wn * snapshot[nbr_id].astype(np.float64)
                    w_sum += wn
                if w_sum <= 1e-10:
                    continue
                target = (acc / w_sum).astype(np.float32)

            if np.isfinite(target).all():
                g.uvs_np[nid] = (1.0 - w_eff) * snapshot[nid] + w_eff * target

    if commit:
        write_uv_nodes_to_mesh(mesh, g)
    return int(len(indices))


def apply_uv_pinch_stroke(
    mesh: bpy.types.Mesh,
    hit_pos_local,
    hit_poly_idx: int,
    radius_3d: float,
    strength: float,
    pin_borders: bool = True,
    invert: bool = False,
    graph: Optional[UVGraph] = None,
    commit: bool = True,
) -> int:
    """Gently pull UVs toward (or push away from) the hit point UV with clamped per-dab step."""
    g = graph if graph is not None else build_uv_node_graph(mesh)
    if len(g.nodes) == 0 or not (0 <= hit_poly_idx < len(g.poly_nodes)):
        return 0

    hit_p = np.asarray(hit_pos_local, dtype=np.float32)
    hit_uv = _hit_poly_barycentric_uv(g, hit_poly_idx, hit_p)
    hit_island = int(g.poly_island[hit_poly_idx])

    diffs = g.positions_np - hit_p[None, :]
    dists = np.linalg.norm(diffs, axis=1)
    mask = (g.islands_np == hit_island) & (dists <= float(max(radius_3d, 1e-6)))
    if pin_borders:
        mask &= ~g.is_border_np
    indices = np.nonzero(mask)[0]
    if len(indices) == 0:
        return 0

    t = np.clip(1.0 - dists[indices] / float(max(radius_3d, 1e-6)), 0.0, 1.0)
    cubic_falloff = (t * t * t).astype(np.float32)
    s_clamped = float(np.clip(strength, 0.01, 1.0))
    sign = -0.07 if invert else 0.07
    weights = (cubic_falloff * s_clamped * sign)[:, None]

    delta = weights * (hit_uv[None, :] - g.uvs_np[indices])
    max_step = 0.025 * s_clamped
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    clamp_scale = np.minimum(1.0, max_step / np.maximum(norms, 1e-8)).astype(np.float32)
    g.uvs_np[indices] = g.uvs_np[indices] + delta * clamp_scale
    if commit:
        write_uv_nodes_to_mesh(mesh, g)
    return int(len(indices))


def apply_uv_expand_stroke(
    mesh: bpy.types.Mesh,
    hit_pos_local,
    hit_poly_idx: int,
    radius_3d: float,
    strength: float,
    pin_borders: bool = True,
    invert: bool = False,
    graph: Optional[UVGraph] = None,
    commit: bool = True,
) -> int:
    """Gently push UVs outward from (or pinch when `invert=True`) the hit point UV."""
    return apply_uv_pinch_stroke(
        mesh=mesh,
        hit_pos_local=hit_pos_local,
        hit_poly_idx=hit_poly_idx,
        radius_3d=radius_3d,
        strength=strength,
        pin_borders=pin_borders,
        invert=(not invert),
        graph=graph,
        commit=commit,
    )


# ---------------------------------------------------------------------------
# Sculpt Modal State, Anchored Radius/Strength Adjust & GPU Overlay
# ---------------------------------------------------------------------------

def compute_anchored_brush_adjust(
    mode: str,
    anchor: tuple[float, float],
    mouse: tuple[float, float],
    cur_radius: float,
    orig_val: float,
) -> float:
    """Compute adjusted brush Radius (`15..300`) or Strength (`0.05..1.0`) from distance to anchored center."""
    dist = math.hypot(float(mouse[0]) - float(anchor[0]), float(mouse[1]) - float(anchor[1]))
    if dist < 3.0:
        return float(orig_val)
    if str(mode).upper() == "RADIUS":
        return max(15.0, min(300.0, dist))
    return max(0.05, min(1.0, dist / max(float(cur_radius), 30.0)))


_SCULPT_STATE: dict = {
    "active": False,
    "stop": False,
    "area_ptr": 0,
    "cursor": (0.0, 0.0),
    "anchor": (0.0, 0.0),
    "mouse_live": (0.0, 0.0),
    "inside_window": False,
    "draw_handle": None,
    "adjust_mode": None,  # None | "RADIUS" | "STRENGTH"
    "adjust_orig_val": 0.0,
}


def is_sculpt_active() -> bool:
    return bool(_SCULPT_STATE["active"])


def _draw_sculpt_cursor_px() -> None:
    if not _SCULPT_STATE["active"]:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != _SCULPT_STATE["area_ptr"]:
        return
    region = ctx.region
    if region is None:
        return
    adjust_mode = _SCULPT_STATE["adjust_mode"]
    if adjust_mode is None and not _SCULPT_STATE["inside_window"]:
        return
    settings = getattr(ctx.scene, "autouv_settings", None)
    if settings is None:
        return

    center_win = _SCULPT_STATE["anchor"] if adjust_mode is not None else _SCULPT_STATE["cursor"]
    cx = float(center_win[0]) - region.x
    cy = float(center_win[1]) - region.y
    scale = max(0.75, float(getattr(ctx.preferences.system, "ui_scale", 1.0)))
    rad = float(settings.uv_brush_radius)
    strength = float(settings.uv_brush_strength)
    brush = str(settings.uv_brush_type)

    col_map = {
        "GRAB": (0.31, 0.68, 1.0, 0.92),
        "RELAX": (0.25, 0.85, 0.65, 0.92),
        "PINCH": (0.98, 0.68, 0.25, 0.92),
        "EXPAND": (0.95, 0.42, 0.72, 0.92),
    }
    ring_col = col_map.get(brush, (1.0, 1.0, 1.0, 0.9))

    def _circle_tris(r_out: float, width: float, segs: int = 44):
        r_in = max(0.5, r_out - width)
        pts_o = [(cx + r_out * math.cos(2.0 * math.pi * i / segs), cy + r_out * math.sin(2.0 * math.pi * i / segs)) for i in range(segs)]
        pts_i = [(cx + r_in * math.cos(2.0 * math.pi * i / segs), cy + r_in * math.sin(2.0 * math.pi * i / segs)) for i in range(segs)]
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend((pts_o[i], pts_o[j], pts_i[j]))
            tris.extend((pts_o[i], pts_i[j], pts_i[i]))
        return tris

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    try:
        outer_batch = batch_for_shader(shader, "TRIS", {"pos": _circle_tris(rad, 2.0 * scale)})
        shader.bind()
        shader.uniform_float("color", ring_col)
        outer_batch.draw(shader)

        inner_r = max(4.0, rad * strength)
        inner_batch = batch_for_shader(shader, "TRIS", {"pos": _circle_tris(inner_r, 1.2 * scale)})
        shader.uniform_float("color", (ring_col[0], ring_col[1], ring_col[2], 0.50 if adjust_mode != "STRENGTH" else 0.92))
        inner_batch.draw(shader)

        if adjust_mode is not None:
            mx = float(_SCULPT_STATE["mouse_live"][0]) - region.x
            my = float(_SCULPT_STATE["mouse_live"][1]) - region.y
            dx, dy = mx - cx, my - cy
            ln = math.hypot(dx, dy)
            if ln > 1.0:
                nx, ny = (-dy / ln) * (0.9 * scale), (dx / ln) * (0.9 * scale)
                line_tris = [
                    (cx - nx, cy - ny),
                    (cx + nx, cy + ny),
                    (mx + nx, my + ny),
                    (cx - nx, cy - ny),
                    (mx + nx, my + ny),
                    (mx - nx, my - ny),
                ]
                l_batch = batch_for_shader(shader, "TRIS", {"pos": line_tris})
                shader.uniform_float("color", (1.0, 1.0, 1.0, 0.55))
                l_batch.draw(shader)
    finally:
        gpu.state.blend_set("NONE")

    font_id = 0
    blf.size(font_id, int(11.0 * scale))
    blf.color(font_id, 0.96, 0.97, 1.0, 0.95)
    mode_lbl = brush.title()
    blf.position(font_id, 18.0 * scale, 18.0 * scale, 0.0)
    blf.draw(font_id, f"3D UV Sculpt: {mode_lbl} | Radius(F): {rad:.0f}px | Strength(Shift+F): {strength:.2f} | 1-4 Switch | Esc Exit")


def _cleanup_sculpt(obj_name: str, prev_mode: str, context: Optional[bpy.types.Context]) -> None:
    _SCULPT_STATE["active"] = False
    _SCULPT_STATE["stop"] = False
    _SCULPT_STATE["adjust_mode"] = None
    handle = _SCULPT_STATE.get("draw_handle")
    if handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        except Exception:
            pass
        _SCULPT_STATE["draw_handle"] = None

    restore_mode = "EDIT" if _UV_EDIT_ACTIVE else prev_mode
    if context is not None and restore_mode != "OBJECT":
        obj = bpy.data.objects.get(obj_name)
        if obj is not None:
            try:
                context.view_layer.objects.active = obj
                if obj.mode != restore_mode:
                    bpy.ops.object.mode_set(mode=restore_mode)
            except Exception:
                pass
    if context is not None and getattr(context, "area", None) is not None:
        context.area.tag_redraw()


def _pixel_radius_to_local_3d(
    win_region, rv3d, obj: bpy.types.Object, hit_pos_local: np.ndarray, pixel_radius: float
) -> float:
    hit_world = obj.matrix_world @ Vector((float(hit_pos_local[0]), float(hit_pos_local[1]), float(hit_pos_local[2])))
    p2d = view3d_utils.location_3d_to_region_2d(win_region, rv3d, hit_world)
    if p2d is None:
        dims = obj.dimensions
        return max(0.05, float(max(dims.x, dims.y, dims.z)) * 0.12)
    off_w = view3d_utils.region_2d_to_location_3d(
        win_region, rv3d, (p2d.x + float(pixel_radius), p2d.y), hit_world
    )
    inv_scale = obj.matrix_world.inverted().to_3x3()
    delta_loc = inv_scale @ (off_w - hit_world)
    return max(1e-4, float(delta_loc.length))


class AUTOUV_OT_toggle_uv_edit(bpy.types.Operator):
    bl_idname = "uv.autouv_toggle_uv_edit"
    bl_label = "Toggle 3D UV Edit Mode"
    bl_description = "Enter or exit 3D Viewport UV Edit Mode (forces Edit Mode, enables UV Checker, binds G/R/S to UVs)"

    def execute(self, context: bpy.types.Context) -> set[str]:
        global _UV_EDIT_ACTIVE, _AUTO_ENABLED_CHECKER, _UV_EDIT_PREV_MODE, _UV_EDIT_OBJ_NAME
        if _UV_EDIT_ACTIVE:
            _SCULPT_STATE["stop"] = True
            _remove_uv_edit_keymaps()
            _UV_EDIT_ACTIVE = False
            if _AUTO_ENABLED_CHECKER:
                checker.set_checker_active(context, False)
                _AUTO_ENABLED_CHECKER = False

            obj = bpy.data.objects.get(_UV_EDIT_OBJ_NAME) or context.active_object
            if obj is not None and obj.type == "MESH" and obj.mode != _UV_EDIT_PREV_MODE:
                try:
                    context.view_layer.objects.active = obj
                    bpy.ops.object.mode_set(mode=_UV_EDIT_PREV_MODE)
                except Exception:
                    pass
            _UV_EDIT_PREV_MODE = "OBJECT"
            _UV_EDIT_OBJ_NAME = ""

            if context.screen is not None:
                for a in context.screen.areas:
                    if a.type == "VIEW_3D":
                        a.tag_redraw()
            self.report({"INFO"}, "Exited 3D UV Edit Mode")
            return {"FINISHED"}

        obj = context.active_object
        if obj is not None and obj.type == "MESH":
            _UV_EDIT_OBJ_NAME = obj.name
            _UV_EDIT_PREV_MODE = obj.mode
            if not obj.data.uv_layers:
                bpy.ops.uv.autouv_unwrap()
        else:
            _UV_EDIT_OBJ_NAME = ""
            _UV_EDIT_PREV_MODE = "OBJECT"

        was_on = checker.is_checker_active(context)
        if not was_on:
            ok, _msg = checker.set_checker_active(context, True)
            _AUTO_ENABLED_CHECKER = bool(ok)
        else:
            checker._set_view3d_material_shading(context)
            _AUTO_ENABLED_CHECKER = False

        if obj is not None and obj.type == "MESH" and obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")

        _install_uv_edit_keymaps()
        _UV_EDIT_ACTIVE = True
        if context.screen is not None:
            for a in context.screen.areas:
                if a.type == "VIEW_3D":
                    a.tag_redraw()
        self.report({"INFO"}, "Entered 3D UV Edit Mode (Edit Mode active, G/R/S transform UVs only)")
        return {"FINISHED"}


class AUTOUV_OT_viewport_sculpt(bpy.types.Operator):
    bl_idname = "uv.autouv_viewport_sculpt"
    bl_label = "3D UV Sculpt Brushes"
    bl_description = "Sculpt UVs directly on the 3D mesh using Grab, Relax, Pinch, and Expand brushes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        global _UV_EDIT_ACTIVE, _AUTO_ENABLED_CHECKER, _UV_EDIT_PREV_MODE, _UV_EDIT_OBJ_NAME
        if _SCULPT_STATE["active"]:
            _SCULPT_STATE["stop"] = True
            return {"CANCELLED"}

        obj = context.active_object
        if obj is None or obj.type != "MESH" or context.area is None or context.area.type != "VIEW_3D":
            return {"CANCELLED"}

        self._obj_name = obj.name
        self._prev_mode = obj.mode
        if not _UV_EDIT_ACTIVE:
            _UV_EDIT_OBJ_NAME = obj.name
            _UV_EDIT_PREV_MODE = obj.mode
            _install_uv_edit_keymaps()
        if self._prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        if not obj.data.uv_layers:
            bpy.ops.uv.autouv_unwrap()

        if not checker.is_checker_active(context):
            ok, _ = checker.set_checker_active(context, True)
            if ok:
                _AUTO_ENABLED_CHECKER = True
        else:
            checker._set_view3d_material_shading(context)
        _UV_EDIT_ACTIVE = True

        self._graph = build_uv_node_graph(obj.data)
        self._stroking = False
        self._grab_plane_pt = None
        self._grab_plane_n = None
        self._grab_last_local = None
        self._grab_radius_3d = 0.25
        self._grab_poly = -1

        _SCULPT_STATE["active"] = True
        _SCULPT_STATE["stop"] = False
        _SCULPT_STATE["area_ptr"] = context.area.as_pointer()
        _SCULPT_STATE["adjust_mode"] = None
        if not bpy.app.background:
            _SCULPT_STATE["draw_handle"] = bpy.types.SpaceView3D.draw_handler_add(
                _draw_sculpt_cursor_px, (), "WINDOW", "POST_PIXEL"
            )

        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        self.report({"INFO"}, "3D UV Sculpt active: Drag to sculpt, F radius, Shift+F strength, 1-4 brush, Esc exit")
        return {"RUNNING_MODAL"}

    def _apply_point_brush(self, context: bpy.types.Context, obj: bpy.types.Object, win_region, rx: float, ry: float, invert: bool) -> None:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is None or context.region_data is None:
            return
        ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
        ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
        inv_mw = obj.matrix_world.inverted()
        o_loc = inv_mw @ ray_o
        d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
        hit, loc, _norm, poly_idx = obj.ray_cast(o_loc, d_loc)
        if not hit:
            return
        hit_p = np.array((loc.x, loc.y, loc.z), dtype=np.float32)
        rad_3d = _pixel_radius_to_local_3d(win_region, context.region_data, obj, hit_p, settings.uv_brush_radius)
        if settings.uv_brush_type == "RELAX":
            apply_uv_relax_stroke(
                obj.data,
                hit_p,
                poly_idx,
                rad_3d,
                settings.uv_brush_strength,
                pin_borders=settings.uv_brush_pin_borders,
                iterations=2,
                graph=self._graph,
                commit=True,
            )
        elif settings.uv_brush_type == "PINCH":
            apply_uv_pinch_stroke(
                obj.data,
                hit_p,
                poly_idx,
                rad_3d,
                settings.uv_brush_strength,
                pin_borders=settings.uv_brush_pin_borders,
                invert=invert,
                graph=self._graph,
                commit=True,
            )
        elif settings.uv_brush_type == "EXPAND":
            apply_uv_expand_stroke(
                obj.data,
                hit_p,
                poly_idx,
                rad_3d,
                settings.uv_brush_strength,
                pin_borders=settings.uv_brush_pin_borders,
                invert=invert,
                graph=self._graph,
                commit=True,
            )

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if _SCULPT_STATE["stop"] or not _SCULPT_STATE["active"]:
            _cleanup_sculpt(self._obj_name, self._prev_mode, context)
            return {"FINISHED"}

        obj = bpy.data.objects.get(self._obj_name)
        if obj is None:
            _cleanup_sculpt(self._obj_name, self._prev_mode, context)
            return {"FINISHED"}

        settings = getattr(context.scene, "autouv_settings", None)
        area = context.area

        # Anchored Radius (F) or Strength (Shift+F) adjust runs even if cursor nears chrome,
        # keeping the brush circle locked at `_SCULPT_STATE["anchor"]` until LMB confirm or Esc/RMB cancel.
        if _SCULPT_STATE["adjust_mode"] is not None:
            _SCULPT_STATE["mouse_live"] = (float(event.mouse_x), float(event.mouse_y))
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                if settings is not None:
                    if _SCULPT_STATE["adjust_mode"] == "RADIUS":
                        settings.uv_brush_radius = _SCULPT_STATE["adjust_orig_val"]
                    else:
                        settings.uv_brush_strength = _SCULPT_STATE["adjust_orig_val"]
                _SCULPT_STATE["adjust_mode"] = None
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                _SCULPT_STATE["adjust_mode"] = None
                _SCULPT_STATE["cursor"] = (float(event.mouse_x), float(event.mouse_y))
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE" and settings is not None:
                new_val = compute_anchored_brush_adjust(
                    _SCULPT_STATE["adjust_mode"],
                    _SCULPT_STATE["anchor"],
                    (float(event.mouse_x), float(event.mouse_y)),
                    float(settings.uv_brush_radius),
                    float(_SCULPT_STATE["adjust_orig_val"]),
                )
                if _SCULPT_STATE["adjust_mode"] == "RADIUS":
                    settings.uv_brush_radius = new_val
                else:
                    settings.uv_brush_strength = new_val
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        # Never swallow N-panel / header / other-area clicks!
        if island_picker._is_mouse_in_chrome_or_other_area(
            context, _SCULPT_STATE["area_ptr"], event.mouse_x, event.mouse_y
        ):
            _SCULPT_STATE["inside_window"] = False
            if area is not None:
                area.tag_redraw()
            return {"PASS_THROUGH"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            _cleanup_sculpt(self._obj_name, self._prev_mode, context)
            return {"FINISHED"}

        if event.type in _NAV_EVENTS or event.alt:
            return {"PASS_THROUGH"}

        if area is None or area.type != "VIEW_3D":
            return {"PASS_THROUGH"}
        win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if win_region is None or context.region_data is None:
            return {"PASS_THROUGH"}

        _SCULPT_STATE["cursor"] = (float(event.mouse_x), float(event.mouse_y))
        _SCULPT_STATE["mouse_live"] = _SCULPT_STATE["cursor"]
        _SCULPT_STATE["inside_window"] = True
        rx = float(event.mouse_x - win_region.x)
        ry = float(event.mouse_y - win_region.y)

        if event.value == "PRESS" and settings is not None:
            if event.type in {"ONE", "NUMPAD_1"}:
                settings.uv_brush_type = "GRAB"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"TWO", "NUMPAD_2"}:
                settings.uv_brush_type = "RELAX"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"THREE", "NUMPAD_3"}:
                settings.uv_brush_type = "PINCH"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"FOUR", "NUMPAD_4"}:
                settings.uv_brush_type = "EXPAND"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "F":
                _SCULPT_STATE["anchor"] = (float(event.mouse_x), float(event.mouse_y))
                _SCULPT_STATE["mouse_live"] = _SCULPT_STATE["anchor"]
                if event.shift:
                    _SCULPT_STATE["adjust_mode"] = "STRENGTH"
                    _SCULPT_STATE["adjust_orig_val"] = float(settings.uv_brush_strength)
                else:
                    _SCULPT_STATE["adjust_mode"] = "RADIUS"
                    _SCULPT_STATE["adjust_orig_val"] = float(settings.uv_brush_radius)
                area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS" and settings is not None:
            self._stroking = True
            if settings.uv_brush_type == "GRAB":
                ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
                ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
                inv_mw = obj.matrix_world.inverted()
                hit, loc, norm, poly_idx = obj.ray_cast(inv_mw @ ray_o, (inv_mw.to_3x3() @ ray_d).normalized())
                if hit:
                    hit_w = obj.matrix_world @ loc
                    norm_w = (obj.matrix_world.to_3x3().inverted().transposed() @ norm).normalized()
                    self._grab_plane_pt = hit_w
                    self._grab_plane_n = norm_w
                    self._grab_last_local = np.array((loc.x, loc.y, loc.z), dtype=np.float32)
                    self._grab_poly = poly_idx
                    self._grab_radius_3d = _pixel_radius_to_local_3d(
                        win_region, context.region_data, obj, self._grab_last_local, settings.uv_brush_radius
                    )
                else:
                    self._grab_poly = -1
            else:
                self._apply_point_brush(context, obj, win_region, rx, ry, bool(event.ctrl))
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self._stroking:
                self._stroking = False
                self._grab_poly = -1
                try:
                    bpy.ops.ed.undo_push(message="AutoUV 3D Sculpt Stroke")
                except Exception:
                    pass
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            if self._stroking and settings is not None:
                if settings.uv_brush_type == "GRAB" and self._grab_poly >= 0 and self._grab_plane_pt is not None:
                    ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
                    ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
                    isect = intersect_line_plane(ray_o, ray_o + ray_d, self._grab_plane_pt, self._grab_plane_n)
                    if isect is not None:
                        cur_loc_v = obj.matrix_world.inverted() @ isect
                        cur_loc = np.array((cur_loc_v.x, cur_loc_v.y, cur_loc_v.z), dtype=np.float32)
                        delta = cur_loc - self._grab_last_local
                        apply_uv_grab_stroke(
                            obj.data,
                            self._grab_last_local,
                            np.array((0.0, 0.0, 1.0), dtype=np.float32),
                            self._grab_poly,
                            delta,
                            self._grab_radius_3d,
                            settings.uv_brush_strength,
                            pin_borders=settings.uv_brush_pin_borders,
                            graph=self._graph,
                            commit=True,
                        )
                        self._grab_last_local = cur_loc
                else:
                    self._apply_point_brush(context, obj, win_region, rx, ry, bool(event.ctrl))
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}


# ---------------------------------------------------------------------------
# 3D UV Transform on Edit-Mode Selection + Proportional Editing + 3D Gizmos
# ---------------------------------------------------------------------------

def build_bmesh_uv_graph(bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem):
    """Build node list `(graph, nodes)` directly from an Edit Mode BMesh."""
    graph = _build_node_graph_from_bm(bm, uv_layer)
    return graph, graph.nodes


def _falloff_weight(dist: float, radius: float, falloff: str) -> float:
    if dist <= 0.0:
        return 1.0
    if radius <= 1e-8 or dist >= radius:
        return 0.0
    u = 1.0 - (dist / radius)
    ft = str(falloff).upper()
    if ft == "SPHERE":
        return math.sqrt(max(0.0, 1.0 - (dist / radius) ** 2))
    if ft == "LINEAR":
        return u
    if ft == "SHARP":
        return u * u
    return 3.0 * u * u - 2.0 * u * u * u


def compute_proportional_weights(
    nodes: list[UVNode],
    seed_nodes: set[int] | list[int],
    prop_size: float,
    falloff: str = "SMOOTH",
) -> dict[int, float]:
    """Compute Dijkstra 3D-distance proportional weights across connected UV-island edges."""
    seeds = [int(s) for s in seed_nodes if 0 <= int(s) < len(nodes)]
    if not seeds:
        return {}
    if prop_size <= 1e-6:
        return {s: 1.0 for s in seeds}

    best_dist: dict[int, float] = {}
    pq: list[tuple[float, int]] = []
    for s in seeds:
        best_dist[s] = 0.0
        heapq.heappush(pq, (0.0, s))

    max_d = float(prop_size)
    while pq:
        d, u = heapq.heappop(pq)
        if d > best_dist.get(u, float("inf")) + 1e-9:
            continue
        for v, elen in nodes[u].neighbors:
            nd = d + float(elen)
            if nd <= max_d and nd < best_dist.get(v, float("inf")) - 1e-9:
                best_dist[v] = nd
                heapq.heappush(pq, (nd, v))

    weights: dict[int, float] = {}
    for nid, d in best_dist.items():
        w = _falloff_weight(d, max_d, falloff)
        if w > 1e-6:
            weights[nid] = w
    return weights


def apply_uv_transform_bmesh(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    orig_loop_uvs: list[tuple[float, float]],
    node_weights: dict[int, float],
    nodes: list[UVNode],
    pivot_uv: tuple[float, float],
    mode: str = "TRANSLATE",
    delta_uv: tuple[float, float] = (0.0, 0.0),
    angle_rad: float = 0.0,
    scale_factor: float = 1.0,
    axis_lock: str = "NONE",
) -> int:
    """Apply proportional Move, Rotate, or Scale from `orig_loop_uvs` onto BMesh loops."""
    all_loops = [lp for f in bm.faces for lp in f.loops]
    px, py = float(pivot_uv[0]), float(pivot_uv[1])
    dx, dy = float(delta_uv[0]), float(delta_uv[1])
    if axis_lock == "U":
        dy = 0.0
    elif axis_lock == "V":
        dx = 0.0

    modified = 0
    for nid, w in node_weights.items():
        if w <= 1e-6 or not (0 <= nid < len(nodes)):
            continue
        for li in nodes[nid].loop_indices:
            if not (0 <= li < len(all_loops)):
                continue
            ou, ov = orig_loop_uvs[li]
            if mode == "TRANSLATE":
                nu = ou + w * dx
                nv = ov + w * dy
            elif mode == "ROTATE":
                a = w * float(angle_rad)
                ca, sa = math.cos(a), math.sin(a)
                rx, ry = ou - px, ov - py
                nu = px + rx * ca - ry * sa
                nv = py + rx * sa + ry * ca
            else:
                sf = 1.0 + w * (float(scale_factor) - 1.0)
                su = 1.0 if axis_lock == "V" else sf
                sv = 1.0 if axis_lock == "U" else sf
                nu = px + (ou - px) * su
                nv = py + (ov - py) * sv

            if math.isfinite(nu) and math.isfinite(nv):
                all_loops[li][uv_layer].uv = (nu, nv)
                modified += 1
    return modified


def _selected_seed_nodes(bm: bmesh.types.BMesh, graph: UVGraph) -> tuple[set[int], Optional[int]]:
    bm.faces.ensure_lookup_table()
    seeds: set[int] = set()
    ref_poly: Optional[int] = None
    for fi, f in enumerate(bm.faces):
        p_nids = graph.poly_nodes[fi]
        for lp, nid in zip(f.loops, p_nids):
            if f.select or lp.vert.select or lp.edge.select:
                seeds.add(nid)
                if ref_poly is None:
                    ref_poly = fi
    return seeds, ref_poly


def compute_selection_tangent_frame(
    obj: bpy.types.Object,
) -> Optional[tuple[Vector, Vector, Vector, Vector]]:
    """Return orthonormal `(centroid_w, tangent_u_w, bitangent_v_w, normal_w)` for Edit Mode selection."""
    if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
        return None
    bm = bmesh.from_edit_mesh(obj.data)
    sel_verts = [v for v in bm.verts if v.select]
    if not sel_verts:
        return None

    mw = obj.matrix_world
    nmat = mw.to_3x3().inverted().transposed()
    centroid_loc = sum((v.co for v in sel_verts), Vector((0.0, 0.0, 0.0))) / len(sel_verts)
    centroid_w = mw @ centroid_loc

    sel_faces = [f for f in bm.faces if f.select]
    if not sel_faces:
        # Derive normal and tangent from faces incident to selected verts
        face_set = {f for v in sel_verts for f in v.link_faces}
        sel_faces = list(face_set)

    norm_acc = Vector((0.0, 0.0, 0.0))
    for f in sel_faces:
        norm_acc += nmat @ f.normal
    if norm_acc.length < 1e-8:
        for v in sel_verts:
            norm_acc += nmat @ v.normal
    if norm_acc.length < 1e-8:
        normal_w = Vector((0.0, 0.0, 1.0))
    else:
        normal_w = norm_acc.normalized()

    uv_layer = bm.loops.layers.uv.active
    tangent_acc = Vector((0.0, 0.0, 0.0))
    if uv_layer is not None:
        rot3 = mw.to_3x3()
        for f in sel_faces:
            if len(f.loops) < 3:
                continue
            l0, l1, l2 = f.loops[0], f.loops[1], f.loops[2]
            e1 = rot3 @ (l1.vert.co - l0.vert.co)
            e2 = rot3 @ (l2.vert.co - l0.vert.co)
            u0 = l0[uv_layer].uv
            u1 = l1[uv_layer].uv
            u2 = l2[uv_layer].uv
            du1, dv1 = u1.x - u0.x, u1.y - u0.y
            du2, dv2 = u2.x - u0.x, u2.y - u0.y
            det_uv = du1 * dv2 - du2 * dv1
            if abs(det_uv) > 1e-10:
                dp_du = (e1 * dv2 - e2 * dv1) / det_uv
                if dp_du.length > 1e-8:
                    tangent_acc += dp_du.normalized()

    t_proj = tangent_acc - normal_w * tangent_acc.dot(normal_w)
    if t_proj.length < 1e-6:
        t_proj = normal_w.orthogonal()
    tangent_w = t_proj.normalized()
    bitangent_w = normal_w.cross(tangent_w).normalized()
    return centroid_w, tangent_w, bitangent_w, normal_w


def _matrix_from_axes(loc: Vector, x_ax: Vector, y_ax: Vector, z_ax: Vector) -> Matrix:
    m = Matrix.Identity(4)
    m.col[0].xyz = x_ax.normalized()
    m.col[1].xyz = y_ax.normalized()
    m.col[2].xyz = z_ax.normalized()
    m.col[3].xyz = loc
    return m


def _basis_from_z(loc: Vector, z_dir: Vector, up_hint: Vector) -> Matrix:
    z = z_dir.normalized()
    x = up_hint.cross(z)
    if x.length < 1e-6:
        x = z.orthogonal()
    x.normalize()
    y = z.cross(x).normalized()
    return _matrix_from_axes(loc, x, y, z)


class AUTOUV_OT_viewport_transform(bpy.types.Operator):
    bl_idname = "uv.autouv_viewport_transform"
    bl_label = "3D UV Transform"
    bl_description = "Move (G), Rotate (R), or Scale (S) selected element UVs directly in the 3D Viewport"
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("TRANSLATE", "Move", "Move UVs of selected mesh elements"),
            ("ROTATE", "Rotate", "Rotate UVs around selection pivot"),
            ("SCALE", "Scale", "Scale UVs around selection pivot"),
        ],
        default="TRANSLATE",
    )
    axis_lock: bpy.props.EnumProperty(
        name="Axis",
        items=[
            ("NONE", "Free", "Free 2D UV transform"),
            ("U", "U Axis", "Constrain UV transform along U axis"),
            ("V", "V Axis", "Constrain UV transform along V axis"),
        ],
        default="NONE",
    )
    release_confirm: bpy.props.BoolProperty(
        name="Release Confirm",
        default=False,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.mode == "EDIT"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        obj = context.active_object
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            return {"CANCELLED"}
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return {"CANCELLED"}
        win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if win_region is None or context.region_data is None:
            return {"CANCELLED"}

        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            self.report({"WARNING"}, "Mesh has no active UV layer")
            return {"CANCELLED"}

        self._graph, self._nodes = build_bmesh_uv_graph(bm, uv_layer)
        self._seeds, ref_poly = _selected_seed_nodes(bm, self._graph)
        if not self._seeds:
            self.report({"WARNING"}, "Select at least one vertex, edge, or face to transform its UVs")
            return {"CANCELLED"}

        self._orig_uvs = [
            (float(lp[uv_layer].uv.x), float(lp[uv_layer].uv.y))
            for f in bm.faces
            for lp in f.loops
        ]

        piv_uv = np.mean([self._nodes[s].uv for s in self._seeds], axis=0)
        piv_3d = np.mean([self._nodes[s].co_3d for s in self._seeds], axis=0)
        self._pivot_uv = (float(piv_uv[0]), float(piv_uv[1]))
        self._pivot_world = obj.matrix_world @ Vector((float(piv_3d[0]), float(piv_3d[1]), float(piv_3d[2])))
        piv_2d = view3d_utils.location_3d_to_region_2d(win_region, context.region_data, self._pivot_world)
        self._pivot_screen = (
            float(piv_2d.x) if piv_2d else 0.5 * win_region.width,
            float(piv_2d.y) if piv_2d else 0.5 * win_region.height,
        )

        self._jac_info = _poly_uv_jacobian(self._graph, ref_poly) if ref_poly is not None else None
        self._start_mouse = (float(event.mouse_x - win_region.x), float(event.mouse_y - win_region.y))
        self._cur_mouse = self._start_mouse
        self._axis_lock = str(self.axis_lock)
        self._area_ptr = area.as_pointer()
        self._draw_handle = None

        self._recompute_weights(context)
        if not bpy.app.background:
            self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
                self._draw_px_cb, (), "WINDOW", "POST_PIXEL"
            )

        context.window_manager.modal_handler_add(self)
        area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _recompute_weights(self, context: bpy.types.Context) -> None:
        settings = getattr(context.scene, "autouv_settings", None)
        prop_on = bool(settings.uv_prop_enabled) if settings else True
        prop_size = float(settings.uv_prop_size) if (settings and prop_on) else 0.0
        falloff = str(settings.uv_prop_falloff) if settings else "SMOOTH"
        self._weights = compute_proportional_weights(self._nodes, self._seeds, prop_size, falloff)

    def _draw_px_cb(self) -> None:
        context = bpy.context
        if context.area is None or context.area.as_pointer() != self._area_ptr:
            return
        region = context.region
        if region is None:
            return
        scale = max(0.75, float(getattr(context.preferences.system, "ui_scale", 1.0)))
        settings = getattr(context.scene, "autouv_settings", None)
        prop_on = bool(settings.uv_prop_enabled) if settings else False
        prop_size = float(settings.uv_prop_size) if settings else 0.35

        if prop_on and context.region_data is not None:
            cam_right = context.region_data.view_rotation @ Vector((1.0, 0.0, 0.0))
            p0 = view3d_utils.location_3d_to_region_2d(region, context.region_data, self._pivot_world)
            p1 = view3d_utils.location_3d_to_region_2d(
                region, context.region_data, self._pivot_world + cam_right * prop_size
            )
            if p0 is not None and p1 is not None:
                rad_px = max(8.0, float((p1 - p0).length))
                cx, cy = float(p0.x), float(p0.y)
                segs = 44
                r_in = max(1.0, rad_px - 1.5 * scale)
                pts_o = [(cx + rad_px * math.cos(2 * math.pi * i / segs), cy + rad_px * math.sin(2 * math.pi * i / segs)) for i in range(segs)]
                pts_i = [(cx + r_in * math.cos(2 * math.pi * i / segs), cy + r_in * math.sin(2 * math.pi * i / segs)) for i in range(segs)]
                tris = []
                for i in range(segs):
                    j = (i + 1) % segs
                    tris.extend((pts_o[i], pts_o[j], pts_i[j], pts_o[i], pts_i[j], pts_i[i]))
                shader = gpu.shader.from_builtin("UNIFORM_COLOR")
                gpu.state.blend_set("ALPHA")
                try:
                    batch = batch_for_shader(shader, "TRIS", {"pos": tris})
                    shader.bind()
                    shader.uniform_float("color", (0.85, 0.90, 1.0, 0.65))
                    batch.draw(shader)
                finally:
                    gpu.state.blend_set("NONE")

        font_id = 0
        blf.size(font_id, int(11.0 * scale))
        blf.color(font_id, 0.96, 0.97, 1.0, 0.95)
        prop_txt = f"PropSize(Wheel): {prop_size:.2f}" if prop_on else "Prop: Off"
        axis_txt = f" | Axis: {self._axis_lock}" if self._axis_lock != "NONE" else ""
        blf.position(font_id, 18.0 * scale, 18.0 * scale, 0.0)
        blf.draw(font_id, f"3D UV {self.mode.title()}{axis_txt} | {prop_txt} | G/R/S Switch | X/Y U/V Lock | LMB Confirm | Esc Cancel")

    def _finish_cleanup(self, context: bpy.types.Context) -> None:
        if self._draw_handle is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, "WINDOW")
            except Exception:
                pass
            self._draw_handle = None
        if context.area is not None:
            context.area.tag_redraw()

    def _apply_current_delta(self, context: bpy.types.Context, obj: bpy.types.Object, win_region) -> None:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            return

        dx_px = self._cur_mouse[0] - self._start_mouse[0]
        dy_px = self._cur_mouse[1] - self._start_mouse[1]
        delta_uv = (0.0, 0.0)
        angle_rad = 0.0
        scale_factor = 1.0

        if self.mode == "TRANSLATE" and context.region_data is not None:
            p_start = view3d_utils.region_2d_to_location_3d(win_region, context.region_data, self._start_mouse, self._pivot_world)
            p_cur = view3d_utils.region_2d_to_location_3d(win_region, context.region_data, self._cur_mouse, self._pivot_world)
            inv_rot = obj.matrix_world.inverted().to_3x3()
            d_loc = inv_rot @ (p_cur - p_start)
            if self._jac_info is not None:
                t1, t2, jac = self._jac_info
                dt = np.array([float(np.dot((d_loc.x, d_loc.y, d_loc.z), t1)), float(np.dot((d_loc.x, d_loc.y, d_loc.z), t2))])
                duv = jac @ dt
                if np.isfinite(duv).all():
                    delta_uv = (-float(duv[0]), -float(duv[1]))
            else:
                delta_uv = (dx_px * 0.002, dy_px * 0.002)
        elif self.mode == "ROTATE":
            a0 = math.atan2(self._start_mouse[1] - self._pivot_screen[1], self._start_mouse[0] - self._pivot_screen[0])
            a1 = math.atan2(self._cur_mouse[1] - self._pivot_screen[1], self._cur_mouse[0] - self._pivot_screen[0])
            angle_rad = a1 - a0
        else:
            r0 = max(12.0, math.hypot(self._start_mouse[0] - self._pivot_screen[0], self._start_mouse[1] - self._pivot_screen[1]))
            r1 = math.hypot(self._cur_mouse[0] - self._pivot_screen[0], self._cur_mouse[1] - self._pivot_screen[1])
            scale_factor = max(0.05, r1 / r0)

        apply_uv_transform_bmesh(
            bm,
            uv_layer,
            self._orig_uvs,
            self._weights,
            self._nodes,
            self._pivot_uv,
            mode=self.mode,
            delta_uv=delta_uv,
            angle_rad=angle_rad,
            scale_factor=scale_factor,
            axis_lock=self._axis_lock,
        )
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    def _restore_orig(self, obj: bpy.types.Object) -> None:
        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            return
        idx = 0
        for f in bm.faces:
            for lp in f.loops:
                if idx < len(self._orig_uvs):
                    lp[uv_layer].uv = self._orig_uvs[idx]
                idx += 1
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        obj = context.active_object
        if obj is None or obj.mode != "EDIT":
            self._finish_cleanup(context)
            return {"CANCELLED"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._restore_orig(obj)
            self._finish_cleanup(context)
            return {"CANCELLED"}

        if self.release_confirm and event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._finish_cleanup(context)
            return {"FINISHED"}

        if event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            self._finish_cleanup(context)
            return {"FINISHED"}

        area = context.area
        win_region = next((r for r in area.regions if r.type == "WINDOW"), None) if area else None
        if win_region is None:
            return {"PASS_THROUGH"}

        settings = getattr(context.scene, "autouv_settings", None)
        if event.type in {"WHEELUPMOUSE", "PAGE_UP"} and settings is not None:
            settings.uv_prop_size = min(50.0, max(0.01, settings.uv_prop_size * 1.15))
            self._recompute_weights(context)
            self._apply_current_delta(context, obj, win_region)
            area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type in {"WHEELDOWNMOUSE", "PAGE_DOWN"} and settings is not None:
            settings.uv_prop_size = min(50.0, max(0.01, settings.uv_prop_size / 1.15))
            self._recompute_weights(context)
            self._apply_current_delta(context, obj, win_region)
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.value == "PRESS":
            if event.type == "G":
                self.mode = "TRANSLATE"
                self._apply_current_delta(context, obj, win_region)
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "R":
                self.mode = "ROTATE"
                self._apply_current_delta(context, obj, win_region)
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "S":
                self.mode = "SCALE"
                self._apply_current_delta(context, obj, win_region)
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "X":
                self._axis_lock = "NONE" if self._axis_lock == "U" else "U"
                self._apply_current_delta(context, obj, win_region)
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "Y":
                self._axis_lock = "NONE" if self._axis_lock == "V" else "V"
                self._apply_current_delta(context, obj, win_region)
                area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            self._cur_mouse = (float(event.mouse_x - win_region.x), float(event.mouse_y - win_region.y))
            self._apply_current_delta(context, obj, win_region)
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        return {"RUNNING_MODAL"}


class VIEW3D_GGT_autouv_transform(bpy.types.GizmoGroup):
    bl_idname = "VIEW3D_GGT_autouv_transform"
    bl_label = "AutoUV 3D UV Transform Gizmo"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return (
            is_uv_edit_active()
            and not is_sculpt_active()
            and context.mode == "EDIT_MESH"
            and obj is not None
            and obj.type == "MESH"
        )

    def _make_handle(
        self,
        gizmo_type: str,
        mode: str,
        axis_lock: str,
        color: tuple[float, float, float],
        scale_basis: float,
        draw_style: Optional[str] = None,
    ):
        gz = self.gizmos.new(gizmo_type)
        props = gz.target_set_operator(AUTOUV_OT_viewport_transform.bl_idname)
        props.mode = mode
        props.axis_lock = axis_lock
        props.release_confirm = True
        if draw_style is not None and hasattr(gz, "draw_style"):
            gz.draw_style = draw_style
        gz.scale_basis = scale_basis
        gz.color = color
        gz.alpha = 0.72
        gz.color_highlight = tuple(min(1.0, c + 0.25) for c in color)
        gz.alpha_highlight = 1.0
        return gz

    def setup(self, _context: bpy.types.Context) -> None:
        self._move_u = self._make_handle(
            "GIZMO_GT_arrow_3d", "TRANSLATE", "U", (0.95, 0.25, 0.25), 0.72, "NORMAL"
        )
        self._move_v = self._make_handle(
            "GIZMO_GT_arrow_3d", "TRANSLATE", "V", (0.28, 0.88, 0.35), 0.72, "NORMAL"
        )
        self._move_free = self._make_handle(
            "GIZMO_GT_move_3d", "TRANSLATE", "NONE", (0.35, 0.85, 1.0), 0.16, "RING_2D"
        )
        self._rot_ring = self._make_handle(
            "GIZMO_GT_dial_3d", "ROTATE", "NONE", (0.32, 0.65, 1.0), 0.80
        )
        if hasattr(self._rot_ring, "line_width"):
            self._rot_ring.line_width = 2.5
        self._scale_u = self._make_handle(
            "GIZMO_GT_arrow_3d", "SCALE", "U", (1.0, 0.55, 0.18), 0.60, "BOX"
        )
        self._scale_v = self._make_handle(
            "GIZMO_GT_arrow_3d", "SCALE", "V", (0.72, 0.92, 0.22), 0.60, "BOX"
        )
        self._scale_free = self._make_handle(
            "GIZMO_GT_arrow_3d", "SCALE", "NONE", (0.98, 0.78, 0.25), 0.52, "BOX"
        )
        self._all_gizmos = (
            self._move_u,
            self._move_v,
            self._move_free,
            self._rot_ring,
            self._scale_u,
            self._scale_v,
            self._scale_free,
        )

    def _update_handles(self, context: bpy.types.Context) -> None:
        frame = compute_selection_tangent_frame(context.active_object)
        if frame is None:
            for gz in self._all_gizmos:
                gz.hide = True
            return

        centroid, t, b, n = frame
        for gz in self._all_gizmos:
            gz.hide = False

        self._move_u.matrix_basis = _basis_from_z(centroid, t, n)
        self._move_v.matrix_basis = _basis_from_z(centroid, b, n)
        self._move_free.matrix_basis = _matrix_from_axes(centroid, t, b, n)
        self._rot_ring.matrix_basis = _matrix_from_axes(centroid, t, b, n)
        self._scale_u.matrix_basis = _basis_from_z(centroid, -t, n)
        self._scale_v.matrix_basis = _basis_from_z(centroid, -b, n)
        self._scale_free.matrix_basis = _basis_from_z(centroid, (t + b).normalized(), n)

    def refresh(self, context: bpy.types.Context) -> None:
        self._update_handles(context)

    def draw_prepare(self, context: bpy.types.Context) -> None:
        self._update_handles(context)


_CLASSES = (
    AUTOUV_OT_toggle_uv_edit,
    AUTOUV_OT_viewport_sculpt,
    AUTOUV_OT_viewport_transform,
    VIEW3D_GGT_autouv_transform,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    global _UV_EDIT_ACTIVE, _AUTO_ENABLED_CHECKER, _UV_EDIT_PREV_MODE, _UV_EDIT_OBJ_NAME
    _remove_uv_edit_keymaps()
    _UV_EDIT_ACTIVE = False
    _AUTO_ENABLED_CHECKER = False
    _UV_EDIT_PREV_MODE = "OBJECT"
    _UV_EDIT_OBJ_NAME = ""
    _SCULPT_STATE["active"] = False
    _SCULPT_STATE["stop"] = True
    handle = _SCULPT_STATE.get("draw_handle")
    if handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        except Exception:
            pass
        _SCULPT_STATE["draw_handle"] = None

    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False) or "bl_rna" in cls.__dict__:
            try:
                bpy.utils.unregister_class(cls)
            except RuntimeError:
                pass
