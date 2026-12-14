from __future__ import annotations

from collections import deque
import math
import time

import bmesh
import bpy
import numpy as np

from . import foil_bridge
from .properties import (
    PACKING_MODE_ITEMS,
    RESOLUTION_ITEMS,
    SEAM_BIAS_ITEMS,
    SPLIT_DIRECTION_ITEMS,
    UDIM_MODE_ITEMS,
    apply_preset_values,
    delete_user_preset,
    save_user_preset,
    sync_operator_from_settings,
)

_SEAM_UV_EPS = 1e-5
_ISLAND_UV_EPS = 1e-4


def _target_mesh_objects(context: bpy.types.Context) -> list[bpy.types.Object]:
    active = context.active_object
    if active is not None and active.type == "MESH" and active.mode == "EDIT":
        return [active]
    objs = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not objs and active is not None and active.type == "MESH":
        objs = [active]
    return objs


def _mark_uv_seams(
    bm: bmesh.types.BMesh,
    uv_layer: bmesh.types.BMLayerItem,
    selected_only: bool = False,
) -> None:
    for edge in bm.edges:
        if selected_only and not any(f.select for f in edge.link_faces):
            continue
        if len(edge.link_loops) != 2:
            edge.seam = False
            continue

        loop_a, loop_b = edge.link_loops[0], edge.link_loops[1]
        uv_a = {
            loop_a.vert: loop_a[uv_layer].uv,
            loop_a.link_loop_next.vert: loop_a.link_loop_next[uv_layer].uv,
        }
        uv_b = {
            loop_b.vert: loop_b[uv_layer].uv,
            loop_b.link_loop_next.vert: loop_b.link_loop_next[uv_layer].uv,
        }

        v0, v1 = edge.verts[0], edge.verts[1]
        if v0 not in uv_a or v0 not in uv_b or v1 not in uv_a or v1 not in uv_b:
            edge.seam = True
            continue

        split_v0 = (uv_a[v0] - uv_b[v0]).length > _SEAM_UV_EPS
        split_v1 = (uv_a[v1] - uv_b[v1]).length > _SEAM_UV_EPS
        edge.seam = split_v0 or split_v1


def _extract_bmesh_tris(
    bm: bmesh.types.BMesh,
    loop_tris: list[tuple],
    respect_seams: bool,
    selected_only: bool,
    world_matrix=None,
    jitter_vec=None,
    return_vert_map: bool = False,
):
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()

    tris = [t for t in loop_tris if (not selected_only or t[0].face.select)]
    if not tris:
        return None

    if selected_only:
        vert_map: dict[int, int] = {}
        positions_list = []
        faces_list = []
        face_groups_list = []
        used_faces = set()

        def _local_v(bm_v):
            idx = vert_map.get(bm_v.index)
            if idx is None:
                idx = len(positions_list)
                vert_map[bm_v.index] = idx
                co = bm_v.co if world_matrix is None else (world_matrix @ bm_v.co)
                if jitter_vec is not None:
                    co = (co[0] + jitter_vec[0], co[1] + jitter_vec[1], co[2] + jitter_vec[2])
                positions_list.append((float(co[0]), float(co[1]), float(co[2])))
            return idx

        for l0, l1, l2 in tris:
            used_faces.add(l0.face.index)
            faces_list.append((_local_v(l0.vert), _local_v(l1.vert), _local_v(l2.vert)))
            face_groups_list.append(l0.face.index)

        forced_seams = None
        if respect_seams:
            seam_pairs = []
            for edge in bm.edges:
                if edge.seam and any(f.index in used_faces for f in edge.link_faces):
                    v0 = vert_map.get(edge.verts[0].index)
                    v1 = vert_map.get(edge.verts[1].index)
                    if v0 is not None and v1 is not None:
                        seam_pairs.append((v0, v1))
            if seam_pairs:
                forced_seams = np.array(seam_pairs, dtype=np.uint32)

        res = (
            tris,
            np.array(positions_list, dtype=np.float32),
            np.array(faces_list, dtype=np.uint32),
            np.array(face_groups_list, dtype=np.uint32),
            forced_seams,
        )
        return (*res, vert_map) if return_vert_map else res

    if world_matrix is None and jitter_vec is None:
        positions = np.array([v.co for v in bm.verts], dtype=np.float32)
    else:
        pts = []
        for v in bm.verts:
            co = v.co if world_matrix is None else (world_matrix @ v.co)
            if jitter_vec is not None:
                pts.append((co[0] + jitter_vec[0], co[1] + jitter_vec[1], co[2] + jitter_vec[2]))
            else:
                pts.append((co[0], co[1], co[2]))
        positions = np.array(pts, dtype=np.float32)

    faces = np.array(
        [(l0.vert.index, l1.vert.index, l2.vert.index) for (l0, l1, l2) in tris],
        dtype=np.uint32,
    )
    face_groups = np.array([l0.face.index for (l0, _, _) in tris], dtype=np.uint32)

    forced_seams = None
    if respect_seams:
        seam_pairs = [
            (edge.verts[0].index, edge.verts[1].index)
            for edge in bm.edges
            if edge.seam
        ]
        if seam_pairs:
            forced_seams = np.array(seam_pairs, dtype=np.uint32)

    res = (tris, positions, faces, face_groups, forced_seams)
    return (*res, None) if return_vert_map else res


def _write_uvs(tris: list[tuple], uvs: np.ndarray, uv_layer: bmesh.types.BMLayerItem, tile_offset=(0.0, 0.0)) -> None:
    ox, oy = float(tile_offset[0]), float(tile_offset[1])
    for tri_idx, (l0, l1, l2) in enumerate(tris):
        tri_uv = uvs[tri_idx]
        l0[uv_layer].uv = (float(tri_uv[0, 0]) + ox, float(tri_uv[0, 1]) + oy)
        l1[uv_layer].uv = (float(tri_uv[1, 0]) + ox, float(tri_uv[1, 1]) + oy)
        l2[uv_layer].uv = (float(tri_uv[2, 0]) + ox, float(tri_uv[2, 1]) + oy)


def advanced_solver_kwargs(settings) -> dict:
    if settings is None:
        return {
            "hard_crease_deg": 45.0,
            "bevel_cap_deg": 60.0,
            "visibility_weight": 1.0,
            "quad_loop_turn_penalty": 4.5,
            "slim_iters": 24,
            "coaxial_tube_merge": True,
            "max_merge_stretch": 3.8,
            "split_balance": 0.85,
            "split_ratio": 0.50,
            "split_direction": "AUTO_LONGEST",
            "enable_hard_surface_segmentation": True,
        }
    return {
        "hard_crease_deg": float(getattr(settings, "hard_crease_deg", 45.0)),
        "bevel_cap_deg": float(getattr(settings, "bevel_cap_deg", 60.0)),
        "visibility_weight": float(getattr(settings, "visibility_weight", 1.0)),
        "quad_loop_turn_penalty": float(getattr(settings, "quad_loop_turn_penalty", 4.5)),
        "slim_iters": int(getattr(settings, "slim_iters", 24)),
        "coaxial_tube_merge": bool(getattr(settings, "coaxial_tube_merge", True)),
        "max_merge_stretch": float(getattr(settings, "max_merge_stretch", 3.8)),
        "split_balance": float(getattr(settings, "split_balance", 0.85)),
        "split_ratio": float(getattr(settings, "split_ratio", 0.50)),
        "split_direction": str(getattr(settings, "split_direction", "AUTO_LONGEST")),
        "enable_hard_surface_segmentation": bool(
            getattr(settings, "enable_hard_surface_segmentation", True)
        ),
    }


def _merge_forced_seams(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None or len(a) == 0:
        return b
    if b is None or len(b) == 0:
        return a
    return np.vstack([a, b])


def _extract_guidance_for_bm(
    obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    forced_seams: np.ndarray | None,
    vert_map: dict[int, int] | None = None,
):
    from . import overlays, seam_paint

    wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=vert_map)
    if overlays.is_obj_hs_parts_active(obj):
        part_seams = overlays.extract_hs_part_boundary_seams(bm, vert_map=vert_map)
        forced_seams = _merge_forced_seams(forced_seams, part_seams)
    return forced_seams, wp, wv


def _record_stats(context: bpy.types.Context, islands: int, cov_avg: float, udims: int, elapsed_ms: float, pct_over: float, max_s: float) -> None:
    settings = getattr(context.scene, "autouv_settings", None)
    if settings is not None:
        settings.has_stats = True
        settings.last_islands = int(islands)
        settings.last_coverage_pct = float(cov_avg * 100.0)
        settings.last_udims_used = int(max(1, udims))
        settings.last_runtime_ms = float(elapsed_ms)
        settings.last_pct_over_1_5x = float(pct_over)
        settings.last_max_stretch = float(max_s)


def _expand_selection_to_uv_islands(bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem) -> list[bmesh.types.BMFace]:
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    selected_seeds = [f for f in bm.faces if f.select]
    if not selected_seeds:
        return []
    visited = {f.index for f in selected_seeds}
    q = deque(selected_seeds)
    island_faces = list(selected_seeds)
    while q:
        cur = q.popleft()
        for e in cur.edges:
            if len(e.link_faces) != 2:
                continue
            l0, l1 = e.link_loops[0], e.link_loops[1]
            v0, v1 = e.verts[0], e.verts[1]
            ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
            ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
            if v0 not in ua or v0 not in ub or v1 not in ua or v1 not in ub:
                continue
            if (ua[v0] - ub[v0]).length > _ISLAND_UV_EPS or (ua[v1] - ub[v1]).length > _ISLAND_UV_EPS:
                continue
            nxt = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
            if nxt.index not in visited:
                visited.add(nxt.index)
                nxt.select = True
                q.append(nxt)
                island_faces.append(nxt)
    return island_faces


def _fit_uvs_into_box(uvs: np.ndarray, old_tris: list[tuple], uv_layer: bmesh.types.BMLayerItem, inset: float = 0.0) -> np.ndarray:
    old_coords = []
    for l0, l1, l2 in old_tris:
        old_coords.append(tuple(l0[uv_layer].uv))
        old_coords.append(tuple(l1[uv_layer].uv))
        old_coords.append(tuple(l2[uv_layer].uv))
    old_arr = np.array(old_coords, dtype=np.float32)
    old_lo = old_arr.min(axis=0)
    old_hi = old_arr.max(axis=0)
    old_span = old_hi - old_lo

    flat = uvs.reshape(-1, 2)
    new_lo = flat.min(axis=0)
    new_hi = flat.max(axis=0)
    new_span = np.maximum(new_hi - new_lo, 1e-6)

    if old_span[0] > 1e-4 and old_span[1] > 1e-4:
        pad = old_span * inset
        target_lo = old_lo + pad
        target_span = np.maximum(old_span - 2.0 * pad, 1e-4)
        scale = min(float(target_span[0] / new_span[0]), float(target_span[1] / new_span[1]))
        scaled_w = new_span[0] * scale
        scaled_h = new_span[1] * scale
        off_x = float(target_lo[0]) + 0.5 * (float(target_span[0]) - scaled_w)
        off_y = float(target_lo[1]) + 0.5 * (float(target_span[1]) - scaled_h)
        out = uvs.copy()
        out[..., 0] = (out[..., 0] - new_lo[0]) * scale + off_x
        out[..., 1] = (out[..., 1] - new_lo[1]) * scale + off_y
        return out
    return uvs


def fit_uvs_preserve_texel_density(
    uvs: np.ndarray,
    old_tris: list[tuple],
    uv_layer: bmesh.types.BMLayerItem,
    anchor_center: tuple[float, float] | None = None,
    pad: float = 0.005,
) -> np.ndarray:
    """Scale `uvs` to preserve the relative UV/texel area of `old_tris` and anchor at `anchor_center`."""
    sum_old_area = 0.0
    old_min_u, old_min_v = float("inf"), float("inf")
    old_max_u, old_max_v = float("-inf"), float("-inf")
    for l0, l1, l2 in old_tris:
        u0 = l0[uv_layer].uv
        u1 = l1[uv_layer].uv
        u2 = l2[uv_layer].uv
        area2 = 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y))
        sum_old_area += area2
        for u in (u0, u1, u2):
            old_min_u = min(old_min_u, u.x)
            old_min_v = min(old_min_v, u.y)
            old_max_u = max(old_max_u, u.x)
            old_max_v = max(old_max_v, u.y)

    if anchor_center is None:
        if old_min_u <= old_max_u and old_min_v <= old_max_v:
            anchor_center = (0.5 * (old_min_u + old_max_u), 0.5 * (old_min_v + old_max_v))
        else:
            anchor_center = (0.5, 0.5)

    e1 = uvs[:, 1, :] - uvs[:, 0, :]
    e2 = uvs[:, 2, :] - uvs[:, 0, :]
    new_area = float(np.sum(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])))

    flat = uvs.reshape(-1, 2)
    new_lo = flat.min(axis=0)
    new_hi = flat.max(axis=0)
    new_span = np.maximum(new_hi - new_lo, 1e-6)

    if sum_old_area > 1e-8 and new_area > 1e-8:
        scale = math.sqrt(sum_old_area / new_area)
    elif old_min_u <= old_max_u and old_min_v <= old_max_v:
        old_w = max(old_max_u - old_min_u, 1e-4)
        old_h = max(old_max_v - old_min_v, 1e-4)
        scale = min(old_w / float(new_span[0]), old_h / float(new_span[1]))
    else:
        scale = 1.0

    max_allowed_span = max(1e-4, 1.0 - 2.0 * pad)
    max_new_dim = max(float(new_span[0]), float(new_span[1]))
    if max_new_dim * scale > max_allowed_span:
        scale = max_allowed_span / max_new_dim

    scaled_w = float(new_span[0]) * scale
    scaled_h = float(new_span[1]) * scale

    lo_x = min(max(float(anchor_center[0]) - 0.5 * scaled_w, pad), (1.0 - pad) - scaled_w)
    lo_y = min(max(float(anchor_center[1]) - 0.5 * scaled_h, pad), (1.0 - pad) - scaled_h)

    out = uvs.copy()
    out[..., 0] = (out[..., 0] - float(new_lo[0])) * scale + lo_x
    out[..., 1] = (out[..., 1] - float(new_lo[1])) * scale + lo_y
    return out


class AUTOUV_OT_unwrap(bpy.types.Operator):
    bl_idname = "uv.autouv_unwrap"
    bl_label = "AutoUV Unwrap"
    bl_description = "Unwrap and pack UVs using AutoUV while preserving quads and n-gons"
    bl_options = {"REGISTER", "UNDO"}

    resolution: bpy.props.EnumProperty(
        name="Resolution",
        description="Target texture resolution used to scale island margins",
        items=RESOLUTION_ITEMS,
        default="1024",
    )
    margin_px: bpy.props.IntProperty(
        name="Margin (px)",
        description="Minimum gutter between UV islands in pixels at the chosen resolution",
        default=4,
        min=0,
        max=64,
    )
    fast_mode: bpy.props.BoolProperty(
        name="Fast Mode",
        description="Use faster seam visibility and packing approximations",
        default=False,
    )
    respect_seams: bpy.props.BoolProperty(
        name="Respect Existing Seams",
        description="Force Foil to cut along edges already marked as seams",
        default=False,
    )
    mark_output_seams: bpy.props.BoolProperty(
        name="Mark Output Seams",
        description="Mark edges where Foil placed UV splits as seams on the mesh",
        default=False,
    )
    straighten_strips: bpy.props.BoolProperty(
        name="Straighten Strips",
        description="Rectify quad-dominant strips and grids into orthogonal UV islands",
        default=True,
    )
    axis_align_rects: bpy.props.BoolProperty(
        name="Axis-Align Rectangles",
        description="Restrict rectified and rectangular islands to 0/90/180/270-degree packing rotations",
        default=True,
    )
    straighten_tolerance: bpy.props.FloatProperty(
        name="Stretch Tolerance",
        description="Maximum Symmetric Dirichlet mean stretch allowed when straightening curved strips",
        default=3.5,
        min=2.0,
        max=10.0,
    )
    symmetry_x: bpy.props.BoolProperty(
        name="X-Symmetry",
        description="Favor seams along the local X=0 mirror plane and symmetrize cut costs",
        default=False,
    )
    selected_only: bpy.props.BoolProperty(
        name="Selected Faces Only",
        description="In Edit Mode, unwrap only selected faces",
        default=False,
    )
    min_island_faces: bpy.props.IntProperty(
        name="Min Island Quads",
        description="Absorb manifold scraps smaller than this polygon count (0 disables)",
        default=6,
        min=0,
        max=32,
    )
    target_islands: bpy.props.IntProperty(
        name="Target Islands",
        description="Approximate target island count per connected part (0 = Auto)",
        default=0,
        min=0,
        max=64,
    )
    join_islands: bpy.props.FloatProperty(
        name="Join Islands",
        description="Aggressiveness when merging low-stretch adjacent islands",
        default=0.30,
        min=0.0,
        max=1.0,
    )
    seam_bias: bpy.props.EnumProperty(
        name="Seam Bias",
        description="Balance between lower distortion and fewer seams",
        items=SEAM_BIAS_ITEMS,
        default="BALANCED",
    )
    orient_uvs: bpy.props.BoolProperty(
        name="UV Orientation",
        description="Rotate islands so world +Z aligns with +V before packing",
        default=False,
    )
    stack_repeats: bpy.props.BoolProperty(
        name="Stack Repeats",
        description="Stack geometrically identical islands onto shared UV coordinates",
        default=False,
    )
    organic_mode: bpy.props.BoolProperty(
        name="Organic Loop Mode",
        description="Segment anatomical characters along closed quad edge loops and hidden limb seams",
        default=False,
    )
    use_quad_loops: bpy.props.BoolProperty(
        name="Quad-Loop Routing",
        description="Use quad edge-loop seam routing and coaxial tube merging in Hard-Surface mode",
        default=True,
    )
    hard_crease_deg: bpy.props.FloatProperty(
        name="Crease Angle (°)",
        description="Hard-surface dihedral crease threshold in degrees",
        default=45.0,
        min=15.0,
        max=90.0,
    )
    bevel_cap_deg: bpy.props.FloatProperty(
        name="Bevel Cap Threshold (°)",
        description="Two-ring normal angle change for bevel-aware cap separation",
        default=60.0,
        min=20.0,
        max=90.0,
    )
    visibility_weight: bpy.props.FloatProperty(
        name="Visibility Weight",
        description="How strongly seams hide in occluded areas",
        default=1.0,
        min=0.0,
        max=2.0,
    )
    quad_loop_turn_penalty: bpy.props.FloatProperty(
        name="Quad-Loop Turn Penalty",
        description="How strictly seam routing sticks to valence-4 loops",
        default=4.5,
        min=0.0,
        max=10.0,
    )
    slim_iters: bpy.props.IntProperty(
        name="SLIM Iterations",
        description="Maximum SLIM flattening iterations per chart",
        default=24,
        min=5,
        max=100,
    )
    coaxial_tube_merge: bpy.props.BoolProperty(
        name="Coaxial Tube Merge",
        description="Merge coaxial cylindrical sleeves along tubes/limbs",
        default=True,
    )
    max_merge_stretch: bpy.props.FloatProperty(
        name="Max Merge Stretch",
        description="Maximum Symmetric Dirichlet mean stretch ceiling when merging charts",
        default=3.8,
        min=1.5,
        max=12.0,
    )
    enable_hard_surface_segmentation: bpy.props.BoolProperty(
        name="Enable Hard-Surface Segmentation",
        description="Split along sharp creases, normal cones, and beveled caps during Hard-Surface unwrapping",
        default=True,
    )
    packing_mode: bpy.props.EnumProperty(
        name="Packing Mode",
        description="Pack into a single tile or multiple UDIM tiles",
        items=PACKING_MODE_ITEMS,
        default="SINGLE_TILE",
    )
    udim_tiles: bpy.props.IntProperty(
        name="UDIM Tiles",
        description="Number of consecutive UDIM tiles (1001, 1002, ...)",
        default=1,
        min=1,
        max=20,
    )
    udim_mode: bpy.props.EnumProperty(
        name="UDIM Strategy",
        description="How islands are distributed across UDIM tiles",
        items=UDIM_MODE_ITEMS,
        default="FILL_TILES",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def _call_foil(
        self,
        positions,
        faces,
        forced_seams,
        face_groups,
        udim_tiles: int,
        edge_weight_pairs=None,
        edge_weight_values=None,
        settings=None,
    ):
        return foil_bridge.unwrap_with_stats(
            positions=positions,
            faces=faces,
            forced_seams=forced_seams,
            face_groups=face_groups,
            margin_px=int(self.margin_px),
            resolution=int(self.resolution),
            fast=bool(self.fast_mode),
            straighten_strips=bool(self.straighten_strips),
            axis_align_rects=bool(self.axis_align_rects),
            straighten_tolerance=float(self.straighten_tolerance),
            symmetry_x=bool(self.symmetry_x),
            udim_tiles=max(1, int(udim_tiles)),
            min_island_faces=int(self.min_island_faces),
            target_islands=int(self.target_islands),
            join_islands=float(self.join_islands),
            seam_bias=str(self.seam_bias),
            orient_uvs=bool(self.orient_uvs),
            stack_repeats=bool(self.stack_repeats),
            organic_mode=bool(self.organic_mode),
            use_quad_loops=bool(self.use_quad_loops),
            hard_crease_deg=float(self.hard_crease_deg),
            bevel_cap_deg=float(self.bevel_cap_deg),
            visibility_weight=float(self.visibility_weight),
            quad_loop_turn_penalty=float(self.quad_loop_turn_penalty),
            slim_iters=int(self.slim_iters),
            coaxial_tube_merge=bool(self.coaxial_tube_merge),
            max_merge_stretch=float(self.max_merge_stretch),
            split_balance=float(getattr(settings, "split_balance", 0.85)) if settings is not None else 0.85,
            split_ratio=float(getattr(settings, "split_ratio", 0.50)) if settings is not None else 0.50,
            split_direction=str(getattr(settings, "split_direction", "AUTO_LONGEST")) if settings is not None else "AUTO_LONGEST",
            enable_hard_surface_segmentation=bool(self.enable_hard_surface_segmentation),
            edge_weight_pairs=edge_weight_pairs,
            edge_weight_values=edge_weight_values,
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        if not targets:
            self.report({"WARNING"}, "No mesh object selected to unwrap")
            return {"CANCELLED"}

        settings = getattr(context.scene, "autouv_settings", None)
        active = context.active_object
        is_edit = active is not None and active.type == "MESH" and active.mode == "EDIT"
        use_udim = self.packing_mode == "UDIM" or self.udim_tiles > 1 or self.udim_mode != "FILL_TILES"
        udim_strategy = self.udim_mode if use_udim else "SINGLE"
        req_tiles = max(1, int(self.udim_tiles)) if (use_udim and udim_strategy == "FILL_TILES") else 1

        t_start = time.perf_counter()
        total_islands = 0
        total_cov_sum = 0.0
        cov_runs = 0
        udims_used = 1
        pct_over_sum = 0.0
        worst_stretch = 1.0

        bms: list[tuple[bpy.types.Object, bmesh.types.BMesh, bmesh.types.BMLayerItem, list]] = []
        try:
            for obj in targets:
                mesh = obj.data
                bm = bmesh.from_edit_mesh(mesh) if is_edit else bmesh.new()
                if not is_edit:
                    bm.from_mesh(mesh)
                if len(bm.verts) == 0 or len(bm.faces) == 0:
                    if not is_edit:
                        bm.free()
                    continue
                uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()
                loop_tris = bm.calc_loop_triangles()
                if not loop_tris:
                    if not is_edit:
                        bm.free()
                    continue
                bms.append((obj, bm, uv_layer, loop_tris))

            if not bms:
                self.report({"WARNING"}, "Target mesh(es) have no geometry to unwrap")
                return {"CANCELLED"}

            if udim_strategy == "BY_OBJECT":
                udims_used = len(bms)
                for obj_idx, (obj, bm, uv_layer, loop_tris) in enumerate(bms):
                    extracted = _extract_bmesh_tris(
                        bm,
                        loop_tris,
                        respect_seams=bool(self.respect_seams),
                        selected_only=(bool(self.selected_only) if is_edit else False),
                        return_vert_map=True,
                    )
                    if extracted is None:
                        continue
                    tris, pos, faces, groups, forced_seams, vert_map = extracted
                    forced_seams, wp, wv = _extract_guidance_for_bm(
                        obj, bm, forced_seams, vert_map=vert_map
                    )
                    uvs, stats = self._call_foil(
                        pos, faces, forced_seams, groups, udim_tiles=1,
                        edge_weight_pairs=wp, edge_weight_values=wv, settings=settings,
                    )
                    tile_off = (obj_idx % 10, obj_idx // 10)
                    _write_uvs(tris, uvs, uv_layer, tile_offset=tile_off)
                    if self.mark_output_seams:
                        _mark_uv_seams(bm, uv_layer, selected_only=(bool(self.selected_only) if is_edit else False))
                    total_islands += stats["chart_count"]
                    total_cov_sum += stats["pack_coverage"]
                    pct_over_sum += stats["pct_over_1_5x"]
                    worst_stretch = max(worst_stretch, stats["max_stretch"])
                    cov_runs += 1

            elif udim_strategy == "BY_MATERIAL":
                mat_groups: list[tuple] = []
                mat_tile_map: dict[int, int] = {}
                for obj, bm, uv_layer, loop_tris in bms:
                    bm.faces.ensure_lookup_table()
                    selected_flag = bool(self.selected_only) if is_edit else False
                    active_tris = [t for t in loop_tris if (not selected_flag or t[0].face.select)]
                    by_mat: dict[int, list[tuple]] = {}
                    for tri in active_tris:
                        m_idx = int(tri[0].face.material_index)
                        by_mat.setdefault(m_idx, []).append(tri)
                    for m_idx in sorted(by_mat.keys()):
                        tile_id = mat_tile_map.get(m_idx)
                        if tile_id is None:
                            tile_id = len(mat_tile_map)
                            mat_tile_map[m_idx] = tile_id
                        mat_groups.append((obj, bm, uv_layer, by_mat[m_idx], tile_id))

                if not mat_groups:
                    self.report({"WARNING"}, "No faces found to unwrap")
                    return {"CANCELLED"}

                udims_used = max(1, len(mat_tile_map))
                for obj, bm, uv_layer, mat_tris, tile_id in mat_groups:
                    vert_map: dict[int, int] = {}
                    pos_list = []
                    faces_list = []
                    groups_list = []
                    used_f = set()

                    def _lv(v):
                        idx = vert_map.get(v.index)
                        if idx is None:
                            idx = len(pos_list)
                            vert_map[v.index] = idx
                            pos_list.append((float(v.co[0]), float(v.co[1]), float(v.co[2])))
                        return idx

                    for l0, l1, l2 in mat_tris:
                        used_f.add(l0.face.index)
                        faces_list.append((_lv(l0.vert), _lv(l1.vert), _lv(l2.vert)))
                        groups_list.append(l0.face.index)

                    forced = None
                    if self.respect_seams:
                        seams = []
                        for e in bm.edges:
                            if e.seam and any(f.index in used_f for f in e.link_faces):
                                a = vert_map.get(e.verts[0].index)
                                b = vert_map.get(e.verts[1].index)
                                if a is not None and b is not None:
                                    seams.append((a, b))
                        if seams:
                            forced = np.array(seams, dtype=np.uint32)

                    forced, wp, wv = _extract_guidance_for_bm(obj, bm, forced, vert_map=vert_map)
                    uvs, stats = self._call_foil(
                        np.array(pos_list, dtype=np.float32),
                        np.array(faces_list, dtype=np.uint32),
                        forced,
                        np.array(groups_list, dtype=np.uint32),
                        udim_tiles=1,
                        edge_weight_pairs=wp,
                        edge_weight_values=wv,
                        settings=settings,
                    )
                    tile_off = (tile_id % 10, tile_id // 10)
                    _write_uvs(mat_tris, uvs, uv_layer, tile_offset=tile_off)
                    total_islands += stats["chart_count"]
                    total_cov_sum += stats["pack_coverage"]
                    pct_over_sum += stats["pct_over_1_5x"]
                    worst_stretch = max(worst_stretch, stats["max_stretch"])
                    cov_runs += 1

                if self.mark_output_seams:
                    for _obj, bm, uv_layer, _loop_tris in bms:
                        _mark_uv_seams(bm, uv_layer, selected_only=(bool(self.selected_only) if is_edit else False))

            elif len(bms) == 1:
                obj, bm, uv_layer, loop_tris = bms[0]
                sel_flag = bool(self.selected_only) if is_edit else False
                extracted = _extract_bmesh_tris(
                    bm,
                    loop_tris,
                    respect_seams=bool(self.respect_seams),
                    selected_only=sel_flag,
                    return_vert_map=True,
                )
                if extracted is None:
                    self.report({"WARNING"}, "No selected faces to unwrap")
                    return {"CANCELLED"}
                tris, pos, faces, groups, forced_seams, vert_map = extracted
                forced_seams, wp, wv = _extract_guidance_for_bm(
                    obj, bm, forced_seams, vert_map=vert_map
                )
                uvs, stats = self._call_foil(
                    pos, faces, forced_seams, groups, udim_tiles=req_tiles,
                    edge_weight_pairs=wp, edge_weight_values=wv, settings=settings,
                )
                _write_uvs(tris, uvs, uv_layer)
                if self.mark_output_seams:
                    _mark_uv_seams(bm, uv_layer, selected_only=sel_flag)
                total_islands = stats["chart_count"]
                total_cov_sum = stats["pack_coverage"]
                pct_over_sum = stats["pct_over_1_5x"]
                worst_stretch = stats["max_stretch"]
                cov_runs = 1
                udims_used = stats["udim_tiles_used"]

            else:
                all_pos = []
                all_faces = []
                all_groups = []
                all_seams = []
                all_wp = []
                all_wv = []
                slices = []
                v_offset = 0
                tri_offset = 0
                g_offset = 0

                for obj_idx, (obj, bm, uv_layer, loop_tris) in enumerate(bms):
                    scale_only = obj.matrix_world.to_3x3()
                    jitter = (obj_idx * 1.13e-5, obj_idx * 1.97e-5, obj_idx * 2.71e-5)
                    extracted = _extract_bmesh_tris(
                        bm,
                        loop_tris,
                        respect_seams=bool(self.respect_seams),
                        selected_only=False,
                        world_matrix=scale_only,
                        jitter_vec=jitter,
                        return_vert_map=True,
                    )
                    if extracted is None:
                        continue
                    tris, pos, faces, groups, forced, vert_map = extracted
                    forced, wp, wv = _extract_guidance_for_bm(obj, bm, forced, vert_map=vert_map)
                    all_pos.append(pos)
                    all_faces.append(faces + v_offset)
                    all_groups.append(groups + g_offset)
                    if forced is not None and len(forced) > 0:
                        all_seams.append(forced + v_offset)
                    if wp is not None and wv is not None and len(wp) > 0:
                        all_wp.append(wp + v_offset)
                        all_wv.append(wv)
                    n_tris = len(tris)
                    slices.append((bm, uv_layer, tris, tri_offset, tri_offset + n_tris))
                    v_offset += len(pos)
                    tri_offset += n_tris
                    g_offset += int(groups.max()) + 1 if len(groups) > 0 else 0

                if not slices:
                    self.report({"WARNING"}, "No geometry found in selected objects")
                    return {"CANCELLED"}

                merged_pos = np.vstack(all_pos)
                merged_faces = np.vstack(all_faces)
                merged_groups = np.concatenate(all_groups)
                merged_seams = np.vstack(all_seams) if all_seams else None
                merged_wp = np.vstack(all_wp) if all_wp else None
                merged_wv = np.concatenate(all_wv) if all_wv else None

                uvs, stats = self._call_foil(
                    merged_pos,
                    merged_faces,
                    merged_seams,
                    merged_groups,
                    udim_tiles=req_tiles,
                    edge_weight_pairs=merged_wp,
                    edge_weight_values=merged_wv,
                    settings=settings,
                )
                for bm, uv_layer, tris, s0, s1 in slices:
                    _write_uvs(tris, uvs[s0:s1], uv_layer)
                    if self.mark_output_seams:
                        _mark_uv_seams(bm, uv_layer, selected_only=False)
                total_islands = stats["chart_count"]
                total_cov_sum = stats["pack_coverage"]
                pct_over_sum = stats["pct_over_1_5x"]
                worst_stretch = stats["max_stretch"]
                cov_runs = 1
                udims_used = stats["udim_tiles_used"]

            for obj, bm, _uv_layer, _loop_tris in bms:
                mesh = obj.data
                if is_edit:
                    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
                else:
                    bm.to_mesh(mesh)
                    mesh.update()
        except Exception as exc:
            self.report({"ERROR"}, f"Foil unwrap failed: {exc}")
            return {"CANCELLED"}
        finally:
            if not is_edit:
                for _obj, bm, _uv, _lt in bms:
                    bm.free()

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _record_stats(
            context,
            islands=total_islands,
            cov_avg=total_cov_sum / max(1, cov_runs),
            udims=udims_used,
            elapsed_ms=elapsed_ms,
            pct_over=pct_over_sum / max(1, cov_runs),
            max_s=worst_stretch,
        )
        return {"FINISHED"}


class AUTOUV_OT_unwrap_organic(bpy.types.Operator):
    bl_idname = "uv.autouv_unwrap_organic"
    bl_label = "Unwrap (Organic)"
    bl_description = "Apply Organic workflow defaults (X-symmetry, fewer seams, no strip flattening) and unwrap"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is not None:
            apply_preset_values(settings, "ORGANIC")
            kwargs = {}
            class _Dummy:
                pass
            dummy = _Dummy()
            sync_operator_from_settings(dummy, settings)
            kwargs = {k: getattr(dummy, k) for k in dir(dummy) if not k.startswith("_")}
            return bpy.ops.uv.autouv_unwrap(**kwargs)
        return bpy.ops.uv.autouv_unwrap(
            organic_mode=True,
            symmetry_x=True,
            seam_bias="FEWER_SEAMS",
            straighten_strips=False,
            join_islands=0.45,
            min_island_faces=6,
        )


class AUTOUV_OT_unwrap_smart(bpy.types.Operator):
    bl_idname = "uv.autouv_unwrap_smart"
    bl_label = "Smart UV (Hard Surface)"
    bl_description = "Apply Smart UV Hard-Surface defaults (bevel crease cuts, straighten strips, axis-align) and unwrap"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is not None:
            apply_preset_values(settings, "HARD_SURFACE")
            class _Dummy:
                pass
            dummy = _Dummy()
            sync_operator_from_settings(dummy, settings)
            kwargs = {k: getattr(dummy, k) for k in dir(dummy) if not k.startswith("_")}
            return bpy.ops.uv.autouv_unwrap(**kwargs)
        return bpy.ops.uv.autouv_unwrap(
            organic_mode=False,
            use_quad_loops=True,
            straighten_strips=True,
            axis_align_rects=True,
            seam_bias="BALANCED",
            min_island_faces=6,
        )


class AUTOUV_OT_unwrap_classic(bpy.types.Operator):
    bl_idname = "uv.autouv_unwrap_classic"
    bl_label = "Classic Unwrap (Legacy)"
    bl_description = "Run the classic Hard-Surface / Normal Foil unwrapper without quad-loop routing or coaxial tube merging"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is not None:
            apply_preset_values(settings, "CLASSIC")
            class _Dummy:
                pass
            dummy = _Dummy()
            sync_operator_from_settings(dummy, settings)
            kwargs = {k: getattr(dummy, k) for k in dir(dummy) if not k.startswith("_")}
            return bpy.ops.uv.autouv_unwrap(**kwargs)
        return bpy.ops.uv.autouv_unwrap(
            organic_mode=False,
            use_quad_loops=False,
            straighten_strips=True,
            axis_align_rects=True,
            seam_bias="BALANCED",
            min_island_faces=6,
        )


class AUTOUV_OT_preview_seams(bpy.types.Operator):
    bl_idname = "uv.autouv_preview_seams"
    bl_label = "Preview Seams"
    bl_description = "Predict and mark viewport seams without flattening or modifying existing UVs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        if not targets:
            return {"CANCELLED"}

        settings = getattr(context.scene, "autouv_settings", None)
        fast = bool(settings.fast_mode) if settings is not None else False
        sym_x = bool(settings.symmetry_x) if settings is not None else False
        org_mode = bool(settings.organic_mode) if settings is not None else False
        use_ql = bool(settings.use_quad_loops) if settings is not None else True
        respect = bool(settings.respect_seams) if settings is not None else False
        hard_crease = float(settings.hard_crease_deg) if settings is not None else 45.0
        bevel_cap = float(settings.bevel_cap_deg) if settings is not None else 60.0
        vis_weight = float(settings.visibility_weight) if settings is not None else 1.0
        turn_pen = float(settings.quad_loop_turn_penalty) if settings is not None else 4.5
        enable_hs = bool(settings.enable_hard_surface_segmentation) if settings is not None else True

        active = context.active_object
        is_edit = active is not None and active.type == "MESH" and active.mode == "EDIT"

        total_marked = 0
        for obj in targets:
            bm = bmesh.from_edit_mesh(obj.data) if is_edit else bmesh.new()
            try:
                if not is_edit:
                    bm.from_mesh(obj.data)
                loop_tris = bm.calc_loop_triangles()
                extracted = _extract_bmesh_tris(bm, loop_tris, respect_seams=respect, selected_only=False)
                if extracted is None:
                    continue
                _tris, pos, faces, groups, forced_seams = extracted
                forced_seams, wp, wv = _extract_guidance_for_bm(obj, bm, forced_seams, vert_map=None)
                seam_pairs = foil_bridge.preview_seams(
                    positions=pos,
                    faces=faces,
                    forced_seams=forced_seams,
                    face_groups=groups,
                    fast=fast,
                    symmetry_x=sym_x,
                    organic_mode=org_mode,
                    use_quad_loops=use_ql,
                    hard_crease_deg=hard_crease,
                    bevel_cap_deg=bevel_cap,
                    visibility_weight=vis_weight,
                    quad_loop_turn_penalty=turn_pen,
                    enable_hard_surface_segmentation=enable_hs,
                    edge_weight_pairs=wp,
                    edge_weight_values=wv,
                )
                pair_set = {
                    (int(min(a, b)), int(max(a, b))) for a, b in seam_pairs.tolist()
                }
                for edge in bm.edges:
                    k = (min(edge.verts[0].index, edge.verts[1].index), max(edge.verts[0].index, edge.verts[1].index))
                    edge.seam = k in pair_set
                    if edge.seam:
                        total_marked += 1

                if is_edit:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                else:
                    bm.to_mesh(obj.data)
                    obj.data.update()
            finally:
                if not is_edit:
                    bm.free()

        self.report({"INFO"}, f"Previewed {total_marked} seam edge(s)")
        return {"FINISHED"}


class AUTOUV_OT_merge_islands(bpy.types.Operator):
    bl_idname = "uv.autouv_merge_islands"
    bl_label = "Merge Selected Islands"
    bl_description = "Clear seams between selected faces/islands and re-unwrap them together into one island"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import island_picker

        obj = context.active_object
        if obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")

        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()

        islands, face_to_island = island_picker._compute_bm_uv_islands(bm, uv_layer)

        sel_mode = tuple(context.tool_settings.mesh_select_mode)
        sel_faces = {f.index for f in bm.faces if f.select}
        if sel_mode == (False, True, False):
            seed_faces = {f.index for e in bm.edges if e.select for f in e.link_faces}
        elif sel_faces:
            seed_faces = sel_faces
        else:
            seed_faces = {f.index for e in bm.edges if e.select for f in e.link_faces}
            if not seed_faces:
                seed_faces = {f.index for v in bm.verts if v.select for f in v.link_faces}

        picked_island_ids = {face_to_island[fi] for fi in seed_faces if fi in face_to_island}
        if len(picked_island_ids) < 2:
            self.report({"WARNING"}, "Select faces or seams across 2+ UV islands")
            return {"CANCELLED"}

        shares_edge = False
        for e in bm.edges:
            if len(e.link_faces) == 2:
                i0 = face_to_island.get(e.link_faces[0].index, -1)
                i1 = face_to_island.get(e.link_faces[1].index, -1)
                if i0 in picked_island_ids and i1 in picked_island_ids and i0 != i1:
                    shares_edge = True
                    break
        if not shares_edge:
            self.report({"WARNING"}, "Selected UV islands do not share an edge")
            return {"CANCELLED"}

        picked_faces = {fi for iid in picked_island_ids for fi in islands[iid]}
        settings = getattr(context.scene, "autouv_settings", None)
        stats = island_picker.join_uv_islands_on_mesh(obj, picked_faces, settings=settings)

        self.report(
            {"INFO"},
            f"Merged {len(picked_island_ids)} islands into {stats['chart_count']} "
            f"({stats['islands_before']} -> {stats['islands_after']} total)",
        )
        return {"FINISHED"}


class AUTOUV_OT_split_selected(bpy.types.Operator):
    bl_idname = "uv.autouv_split_selected"
    bl_label = "Split Selected"
    bl_description = "Split partial selection into its own island, or split selected full island(s) into N pieces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import island_picker

        obj = context.active_object
        if obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")

        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()
        sel_set = {f.index for f in bm.faces if f.select}
        if not sel_set:
            self.report({"WARNING"}, "Select faces to split into a separate island")
            return {"CANCELLED"}

        settings = getattr(context.scene, "autouv_settings", None)
        split_n = int(getattr(settings, "picker_split_count", 2)) if settings else 2

        # Check if any selected face shares a UV-stitched edge with an unselected face.
        has_stitched_boundary = False
        boundary_edges = []
        for e in bm.edges:
            if len(e.link_faces) == 2 and len(e.link_loops) == 2:
                f0_in = e.link_faces[0].index in sel_set
                f1_in = e.link_faces[1].index in sel_set
                if f0_in != f1_in:
                    boundary_edges.append(e)
                    l0, l1 = e.link_loops[0], e.link_loops[1]
                    v0, v1 = e.verts[0], e.verts[1]
                    ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
                    ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
                    if v0 in ua and v0 in ub and v1 in ua and v1 in ub:
                        if (ua[v0] - ub[v0]).length <= _ISLAND_UV_EPS and (ua[v1] - ub[v1]).length <= _ISLAND_UV_EPS:
                            has_stitched_boundary = True

        # Case A: Whole UV island(s) selected -> Best-Split each picked island into `split_n` pieces.
        if not has_stitched_boundary:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            stats = island_picker.split_uv_islands_on_mesh(obj, sel_set, split_count=split_n, settings=settings)
            self.report({"INFO"}, f"Split island(s): {stats['islands_before']} -> {stats['islands_after']} total")
            return {"FINISHED"}

        # Case B: Partial island selected -> cut boundary seams, re-unwrap, and guarantee UV separation.
        islands_before, _ = island_picker._compute_bm_uv_islands(bm, uv_layer)
        for e in boundary_edges:
            e.seam = True

        loop_tris = bm.calc_loop_triangles()
        extracted = _extract_bmesh_tris(bm, loop_tris, respect_seams=True, selected_only=True, return_vert_map=True)
        if extracted is None:
            return {"CANCELLED"}
        tris, pos, faces, groups, forced_seams, vert_map = extracted
        forced_seams, wp, wv = _extract_guidance_for_bm(obj, bm, forced_seams, vert_map=vert_map)

        uvs, _ = foil_bridge.unwrap_with_stats(
            positions=pos,
            faces=faces,
            forced_seams=forced_seams,
            face_groups=groups,
            margin_px=int(settings.margin_px) if settings else 4,
            resolution=int(settings.resolution) if settings else 1024,
            fast=bool(settings.fast_mode) if settings else False,
            straighten_strips=bool(settings.straighten_strips) if settings else True,
            axis_align_rects=bool(settings.axis_align_rects) if settings else True,
            straighten_tolerance=float(settings.straighten_tolerance) if settings else 3.5,
            udim_tiles=1,
            min_island_faces=0,
            target_islands=1,
            join_islands=0.5,
            seam_bias="BALANCED",
            orient_uvs=bool(settings.orient_uvs) if settings else False,
            stack_repeats=False,
            use_quad_loops=bool(settings.use_quad_loops) if settings else True,
            edge_weight_pairs=wp,
            edge_weight_values=wv,
            **advanced_solver_kwargs(settings),
        )

        fitted = fit_uvs_preserve_texel_density(uvs, tris, uv_layer, pad=0.005)
        _write_uvs(tris, fitted, uv_layer)

        # Ensure boundary loops separate from unselected neighbors by >= 0.004 UV units.
        need_inset = False
        for e in boundary_edges:
            l0, l1 = e.link_loops[0], e.link_loops[1]
            v0, v1 = e.verts[0], e.verts[1]
            ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
            ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
            if v0 in ua and v0 in ub and v1 in ua and v1 in ub:
                if (ua[v0] - ub[v0]).length < 0.004 or (ua[v1] - ub[v1]).length < 0.004:
                    need_inset = True
                    break
        if need_inset:
            sel_uvs = [lp[uv_layer].uv for l0, l1, l2 in tris for lp in (l0, l1, l2)]
            if sel_uvs:
                cx = sum(u.x for u in sel_uvs) / len(sel_uvs)
                cy = sum(u.y for u in sel_uvs) / len(sel_uvs)
                off_u = 0.015 if cx < 0.90 else -0.015
                off_v = 0.015 if cy < 0.90 else -0.015
                for u in sel_uvs:
                    u.x = min(0.995, max(0.005, cx + (u.x - cx) * 0.92 + off_u))
                    u.y = min(0.995, max(0.005, cy + (u.y - cy) * 0.92 + off_v))

        _mark_uv_seams(bm, uv_layer, selected_only=True)
        islands_after, _ = island_picker._compute_bm_uv_islands(bm, uv_layer)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"Split selection: {len(islands_before)} -> {len(islands_after)} island(s)")
        return {"FINISHED"}


class AUTOUV_OT_redo_selected_island(bpy.types.Operator):
    bl_idname = "uv.autouv_redo_selected_island"
    bl_label = "Redo Selected Island"
    bl_description = "Re-unwrap only the currently selected UV island(s) in place"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        if obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")

        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active or bm.loops.layers.uv.verify()
        island_faces = _expand_selection_to_uv_islands(bm, uv_layer)
        if not island_faces:
            self.report({"WARNING"}, "Select at least one face on the UV island to redo")
            return {"CANCELLED"}

        loop_tris = bm.calc_loop_triangles()
        extracted = _extract_bmesh_tris(bm, loop_tris, respect_seams=False, selected_only=True)
        if extracted is None:
            return {"CANCELLED"}
        tris, pos, faces, groups, forced_seams = extracted

        settings = getattr(context.scene, "autouv_settings", None)
        uvs, stats = foil_bridge.unwrap_with_stats(
            positions=pos,
            faces=faces,
            forced_seams=forced_seams,
            face_groups=groups,
            margin_px=int(settings.margin_px) if settings else 4,
            resolution=int(settings.resolution) if settings else 1024,
            fast=bool(settings.fast_mode) if settings else False,
            straighten_strips=bool(settings.straighten_strips) if settings else True,
            axis_align_rects=bool(settings.axis_align_rects) if settings else True,
            straighten_tolerance=float(settings.straighten_tolerance) if settings else 3.5,
            symmetry_x=bool(settings.symmetry_x) if settings else False,
            udim_tiles=1,
            min_island_faces=int(settings.min_island_faces) if settings else 6,
            target_islands=int(settings.target_islands) if settings else 0,
            join_islands=float(settings.join_islands) if settings else 0.30,
            seam_bias=str(settings.seam_bias) if settings else "BALANCED",
            orient_uvs=bool(settings.orient_uvs) if settings else False,
            stack_repeats=bool(settings.stack_repeats) if settings else False,
            organic_mode=bool(settings.organic_mode) if settings else False,
            use_quad_loops=bool(settings.use_quad_loops) if settings else True,
            **advanced_solver_kwargs(settings),
        )

        fitted = _fit_uvs_into_box(uvs, tris, uv_layer)
        _write_uvs(tris, fitted, uv_layer)
        if settings is not None and settings.mark_output_seams:
            _mark_uv_seams(bm, uv_layer, selected_only=True)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"Re-unwrapped {len(island_faces)} faces ({stats['chart_count']} island(s))")
        return {"FINISHED"}


class AUTOUV_OT_repack(bpy.types.Operator):
    bl_idname = "uv.autouv_repack"
    bl_label = "Repack"
    bl_description = "Repack existing UV islands with Foil's packer & UDIM settings without re-cutting seams"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        if not targets:
            return {"CANCELLED"}

        settings = getattr(context.scene, "autouv_settings", None)
        res = int(settings.resolution) if settings else 1024
        margin = int(settings.margin_px) if settings else 4
        fast = bool(settings.fast_mode) if settings else False
        axis_align = bool(settings.axis_align_rects) if settings else True
        orient = bool(settings.orient_uvs) if settings else False
        stack = bool(settings.stack_repeats) if settings else False
        udim_tiles = int(settings.udim_tiles) if settings else 1
        udim_mode = str(settings.udim_mode) if settings else "FILL_TILES"
        sel_only = bool(settings.selected_only) if settings else False

        active = context.active_object
        is_edit = active is not None and active.type == "MESH" and active.mode == "EDIT"

        t_start = time.perf_counter()
        total_islands = 0
        cov_sum = 0.0
        cov_runs = 0
        udims_used = 1
        pct_over_sum = 0.0
        worst_stretch = 1.0

        bms = []
        try:
            for obj in targets:
                bm = bmesh.from_edit_mesh(obj.data) if is_edit else bmesh.new()
                if not is_edit:
                    bm.from_mesh(obj.data)
                if len(bm.verts) == 0 or len(bm.faces) == 0 or not bm.loops.layers.uv:
                    if not is_edit:
                        bm.free()
                    continue
                uv_layer = bm.loops.layers.uv.active
                loop_tris = bm.calc_loop_triangles()
                bms.append((obj, bm, uv_layer, loop_tris))

            if not bms:
                self.report({"WARNING"}, "No active UV layer found on target mesh(es)")
                return {"CANCELLED"}

            if udim_mode == "BY_OBJECT":
                udims_used = len(bms)
                for obj_idx, (_obj, bm, uv_layer, loop_tris) in enumerate(bms):
                    extracted = _extract_bmesh_tris(bm, loop_tris, False, sel_only if is_edit else False)
                    if extracted is None:
                        continue
                    tris, pos, faces, groups, _ = extracted
                    cur_uvs = np.array(
                        [[tuple(l0[uv_layer].uv), tuple(l1[uv_layer].uv), tuple(l2[uv_layer].uv)] for l0, l1, l2 in tris],
                        dtype=np.float32,
                    )
                    new_uvs, stats = foil_bridge.pack_existing(
                        pos, faces, cur_uvs, groups, margin, res, fast, axis_align, orient, stack, 1
                    )
                    _write_uvs(tris, new_uvs, uv_layer, tile_offset=(obj_idx % 10, obj_idx // 10))
                    total_islands += stats["chart_count"]
                    cov_sum += stats["pack_coverage"]
                    pct_over_sum += stats["pct_over_1_5x"]
                    worst_stretch = max(worst_stretch, stats["max_stretch"])
                    cov_runs += 1

            elif udim_mode == "BY_MATERIAL":
                mat_groups = []
                mat_tile_map: dict[int, int] = {}
                for obj, bm, uv_layer, loop_tris in bms:
                    bm.faces.ensure_lookup_table()
                    sf = sel_only if is_edit else False
                    active_tris = [t for t in loop_tris if (not sf or t[0].face.select)]
                    by_mat: dict[int, list[tuple]] = {}
                    for tri in active_tris:
                        by_mat.setdefault(int(tri[0].face.material_index), []).append(tri)
                    for m_idx in sorted(by_mat.keys()):
                        tid = mat_tile_map.setdefault(m_idx, len(mat_tile_map))
                        mat_groups.append((obj, bm, uv_layer, by_mat[m_idx], tid))

                udims_used = max(1, len(mat_tile_map))
                for _obj, bm, uv_layer, mat_tris, tid in mat_groups:
                    vert_map: dict[int, int] = {}
                    pos_list, faces_list, groups_list = [], [], []
                    def _lv(v):
                        idx = vert_map.get(v.index)
                        if idx is None:
                            idx = len(pos_list)
                            vert_map[v.index] = idx
                            pos_list.append((float(v.co[0]), float(v.co[1]), float(v.co[2])))
                        return idx
                    cur_uvs = np.array(
                        [[tuple(l0[uv_layer].uv), tuple(l1[uv_layer].uv), tuple(l2[uv_layer].uv)] for l0, l1, l2 in mat_tris],
                        dtype=np.float32,
                    )
                    for l0, l1, l2 in mat_tris:
                        faces_list.append((_lv(l0.vert), _lv(l1.vert), _lv(l2.vert)))
                        groups_list.append(l0.face.index)
                    new_uvs, stats = foil_bridge.pack_existing(
                        np.array(pos_list, dtype=np.float32),
                        np.array(faces_list, dtype=np.uint32),
                        cur_uvs,
                        np.array(groups_list, dtype=np.uint32),
                        margin,
                        res,
                        fast,
                        axis_align,
                        orient,
                        stack,
                        1,
                    )
                    _write_uvs(mat_tris, new_uvs, uv_layer, tile_offset=(tid % 10, tid // 10))
                    total_islands += stats["chart_count"]
                    cov_sum += stats["pack_coverage"]
                    pct_over_sum += stats["pct_over_1_5x"]
                    worst_stretch = max(worst_stretch, stats["max_stretch"])
                    cov_runs += 1

            elif len(bms) == 1:
                _obj, bm, uv_layer, loop_tris = bms[0]
                extracted = _extract_bmesh_tris(bm, loop_tris, False, sel_only if is_edit else False)
                if extracted is None:
                    return {"CANCELLED"}
                tris, pos, faces, groups, _ = extracted
                cur_uvs = np.array(
                    [[tuple(l0[uv_layer].uv), tuple(l1[uv_layer].uv), tuple(l2[uv_layer].uv)] for l0, l1, l2 in tris],
                    dtype=np.float32,
                )
                new_uvs, stats = foil_bridge.pack_existing(
                    pos, faces, cur_uvs, groups, margin, res, fast, axis_align, orient, stack, udim_tiles
                )
                _write_uvs(tris, new_uvs, uv_layer)
                total_islands = stats["chart_count"]
                cov_sum = stats["pack_coverage"]
                pct_over_sum = stats["pct_over_1_5x"]
                worst_stretch = stats["max_stretch"]
                cov_runs = 1
                udims_used = stats["udim_tiles_used"]

            else:
                all_pos, all_faces, all_groups, all_uvs, slices = [], [], [], [], []
                v_off, t_off, g_off = 0, 0, 0
                for obj_idx, (obj, bm, uv_layer, loop_tris) in enumerate(bms):
                    scale_only = obj.matrix_world.to_3x3()
                    jitter = (obj_idx * 1.13e-5, obj_idx * 1.97e-5, obj_idx * 2.71e-5)
                    extracted = _extract_bmesh_tris(bm, loop_tris, False, False, world_matrix=scale_only, jitter_vec=jitter)
                    if extracted is None:
                        continue
                    tris, pos, faces, groups, _ = extracted
                    cur_uvs = np.array(
                        [[tuple(l0[uv_layer].uv), tuple(l1[uv_layer].uv), tuple(l2[uv_layer].uv)] for l0, l1, l2 in tris],
                        dtype=np.float32,
                    )
                    all_pos.append(pos)
                    all_faces.append(faces + v_off)
                    all_groups.append(groups + g_off)
                    all_uvs.append(cur_uvs)
                    slices.append((uv_layer, tris, t_off, t_off + len(tris)))
                    v_off += len(pos)
                    t_off += len(tris)
                    g_off += int(groups.max()) + 1 if len(groups) > 0 else 0
                new_uvs, stats = foil_bridge.pack_existing(
                    np.vstack(all_pos),
                    np.vstack(all_faces),
                    np.vstack(all_uvs),
                    np.concatenate(all_groups),
                    margin,
                    res,
                    fast,
                    axis_align,
                    orient,
                    stack,
                    udim_tiles,
                )
                for uv_layer, tris, s0, s1 in slices:
                    _write_uvs(tris, new_uvs[s0:s1], uv_layer)
                total_islands = stats["chart_count"]
                cov_sum = stats["pack_coverage"]
                pct_over_sum = stats["pct_over_1_5x"]
                worst_stretch = stats["max_stretch"]
                cov_runs = 1
                udims_used = stats["udim_tiles_used"]

            for obj, bm, _uv, _lt in bms:
                if is_edit:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                else:
                    bm.to_mesh(obj.data)
                    obj.data.update()
        except Exception as exc:
            self.report({"ERROR"}, f"Foil repack failed: {exc}")
            return {"CANCELLED"}
        finally:
            if not is_edit:
                for _obj, bm, _uv, _lt in bms:
                    bm.free()

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _record_stats(
            context,
            islands=total_islands,
            cov_avg=cov_sum / max(1, cov_runs),
            udims=udims_used,
            elapsed_ms=elapsed_ms,
            pct_over=pct_over_sum / max(1, cov_runs),
            max_s=worst_stretch,
        )
        return {"FINISHED"}


class AUTOUV_OT_apply_scale(bpy.types.Operator):
    bl_idname = "uv.autouv_apply_scale"
    bl_label = "Apply Scale"
    bl_description = "Apply object scale transforms cleanly to selected mesh objects"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        active = context.active_object
        prev_mode = active.mode if active is not None else "OBJECT"
        if active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        prev_selected = list(context.selected_objects)
        try:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in targets:
                obj.select_set(True)
            if targets:
                context.view_layer.objects.active = targets[0]
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        finally:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in prev_selected:
                if obj.name in bpy.data.objects:
                    obj.select_set(True)
            if active is not None and active.name in bpy.data.objects:
                context.view_layer.objects.active = active
                if prev_mode != "OBJECT":
                    bpy.ops.object.mode_set(mode=prev_mode)

        self.report({"INFO"}, f"Applied scale on {len(targets)} object(s)")
        return {"FINISHED"}


class AUTOUV_OT_sync_udim_grid(bpy.types.Operator):
    bl_idname = "uv.autouv_sync_udim_grid"
    bl_label = "Sync UDIM Grid"
    bl_description = "Create or resize a tiled UDIM image grid matching the configured resolution and tile count"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        res = int(settings.resolution) if settings is not None else 1024
        tile_count = max(1, int(settings.udim_tiles)) if settings is not None else 4

        img_name = "AutoUV_UDIM_Grid"
        img = bpy.data.images.get(img_name)
        if img is not None and img.source != "TILED":
            bpy.data.images.remove(img)
            img = None
        if img is None:
            img = bpy.data.images.new(img_name, width=res, height=res, tiled=True)

        existing_nums = {tile.number for tile in img.tiles}
        needed_nums = {1001 + i for i in range(tile_count)}

        for tile in list(img.tiles):
            if tile.number not in needed_nums and tile.number != 1001:
                img.tiles.remove(tile)

        for num in sorted(needed_nums - existing_nums):
            img.tiles.new(tile_number=num, label=f"UDIM_{num}")

        if hasattr(context, "screen") and context.screen is not None:
            for area in context.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    for space in area.spaces:
                        if space.type == "IMAGE_EDITOR":
                            space.image = img

        self.report({"INFO"}, f"Synced {img_name} ({tile_count} tile(s) at {res}px)")
        return {"FINISHED"}


class AUTOUV_OT_select_flipped(bpy.types.Operator):
    bl_idname = "uv.autouv_select_flipped"
    bl_label = "Select Flipped"
    bl_description = "Select all faces with inverted (clockwise) UV winding"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        if obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")

        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            self.report({"WARNING"}, "Mesh has no active UV layer")
            return {"CANCELLED"}

        context.tool_settings.mesh_select_mode = (False, False, True)
        flipped_count = 0
        for f in bm.faces:
            loops = f.loops
            area2 = 0.0
            n = len(loops)
            for i in range(n):
                u0 = loops[i][uv_layer].uv
                u1 = loops[(i + 1) % n][uv_layer].uv
                area2 += u0.x * u1.y - u1.x * u0.y
            is_flipped = area2 < -1e-10
            f.select = is_flipped
            if is_flipped:
                flipped_count += 1

        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"Selected {flipped_count} flipped UV face(s)")
        return {"FINISHED"}


class AUTOUV_OT_clear_seams(bpy.types.Operator):
    bl_idname = "uv.autouv_clear_seams"
    bl_label = "Clear Seams"
    bl_description = "Clear UV seam marks on selected faces (or entire mesh)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        active = context.active_object
        is_edit = active is not None and active.type == "MESH" and active.mode == "EDIT"
        settings = getattr(context.scene, "autouv_settings", None)
        sel_only = bool(settings.selected_only) if (settings is not None and is_edit) else False

        cleared = 0
        for obj in targets:
            bm = bmesh.from_edit_mesh(obj.data) if is_edit else bmesh.new()
            try:
                if not is_edit:
                    bm.from_mesh(obj.data)
                for edge in bm.edges:
                    if edge.seam and (not sel_only or any(f.select for f in edge.link_faces)):
                        edge.seam = False
                        cleared += 1
                if is_edit:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
                else:
                    bm.to_mesh(obj.data)
                    obj.data.update()
            finally:
                if not is_edit:
                    bm.free()

        self.report({"INFO"}, f"Cleared {cleared} seam edge(s)")
        return {"FINISHED"}


class AUTOUV_OT_save_preset(bpy.types.Operator):
    bl_idname = "uv.autouv_save_preset"
    bl_label = "Save Preset"
    bl_description = "Save current AutoUV settings as a reusable user preset"

    preset_name: bpy.props.StringProperty(
        name="Preset Name",
        description="Name for the saved user preset",
        default="My Preset",
    )

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is None:
            return {"CANCELLED"}
        try:
            pid = save_user_preset(settings, self.preset_name)
        except Exception as exc:
            self.report({"ERROR"}, f"Could not save preset: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved preset '{pid[5:]}'")
        return {"FINISHED"}


class AUTOUV_OT_delete_preset(bpy.types.Operator):
    bl_idname = "uv.autouv_delete_preset"
    bl_label = "Delete Preset"
    bl_description = "Delete the currently selected user-saved preset"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        settings = getattr(context.scene, "autouv_settings", None)
        return settings is not None and str(settings.preset).startswith("USER:")

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is None:
            return {"CANCELLED"}
        cur_name = str(settings.preset)[5:]
        if delete_user_preset(settings):
            self.report({"INFO"}, f"Deleted preset '{cur_name}'")
            return {"FINISHED"}
        return {"CANCELLED"}


class AUTOUV_OT_segment_hard_surface(bpy.types.Operator):
    bl_idname = "uv.autouv_segment_hard_surface"
    bl_label = "Segment Hard-Surface Parts"
    bl_description = "Preview hard-surface part segmentation (creases, bevel caps, planar/cylindrical patches) on the 3D mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import overlays, seam_paint

        targets = _target_mesh_objects(context)
        if not targets:
            return {"CANCELLED"}

        settings = getattr(context.scene, "autouv_settings", None)
        active = context.active_object
        is_edit = active is not None and active.type == "MESH" and active.mode == "EDIT"

        total_parts = 0
        for obj in targets:
            bm = bmesh.from_edit_mesh(obj.data) if is_edit else bmesh.new()
            try:
                if not is_edit:
                    bm.from_mesh(obj.data)
                loop_tris = bm.calc_loop_triangles()
                use_respect = (
                    False
                    if overlays.is_obj_hs_parts_active(obj)
                    else (bool(getattr(settings, "respect_seams", False)) if settings else False)
                )
                extracted = _extract_bmesh_tris(
                    bm,
                    loop_tris,
                    respect_seams=use_respect,
                    selected_only=False,
                )
                if extracted is None:
                    continue
                _tris, pos, faces, groups, forced_seams = extracted
                wp, wv = seam_paint.extract_edge_seam_weights_from_bm(bm, vert_map=None)
                tri_parts, part_count = foil_bridge.segment_hard_surface_parts(
                    positions=pos,
                    faces=faces,
                    forced_seams=forced_seams,
                    face_groups=groups,
                    fast=bool(getattr(settings, "fast_mode", False)) if settings else False,
                    symmetry_x=bool(getattr(settings, "symmetry_x", False)) if settings else False,
                    use_quad_loops=bool(getattr(settings, "use_quad_loops", True)) if settings else True,
                    hard_crease_deg=float(getattr(settings, "hard_crease_deg", 45.0)) if settings else 45.0,
                    bevel_cap_deg=float(getattr(settings, "bevel_cap_deg", 60.0)) if settings else 60.0,
                    visibility_weight=float(getattr(settings, "visibility_weight", 1.0)) if settings else 1.0,
                    quad_loop_turn_penalty=float(getattr(settings, "quad_loop_turn_penalty", 4.5)) if settings else 4.5,
                    edge_weight_pairs=wp,
                    edge_weight_values=wv,
                )
                n_polys = len(bm.faces)
                face_parts = np.zeros(n_polys, dtype=np.int32)
                for gid, pid in zip(groups.tolist(), tri_parts.tolist()):
                    if 0 <= gid < n_polys:
                        face_parts[gid] = int(pid)
                if is_edit:
                    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            finally:
                if not is_edit:
                    bm.free()

            overlays.apply_hs_parts_overlay(context, obj, face_parts, part_count)
            total_parts += part_count

        self.report({"INFO"}, f"Segmented {total_parts} hard-surface part(s)")
        return {"FINISHED"}


class AUTOUV_OT_clear_hs_parts(bpy.types.Operator):
    bl_idname = "uv.autouv_clear_hs_parts"
    bl_label = "Clear Hard-Surface Parts"
    bl_description = "Clear the hard-surface part segmentation overlay and restore viewport shading"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from . import overlays
        return overlays.is_hs_parts_active(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import overlays
        overlays.clear_hs_parts_overlay(context, _target_mesh_objects(context))
        self.report({"INFO"}, "Cleared hard-surface part preview")
        return {"FINISHED"}


_CLASSES = (
    AUTOUV_OT_unwrap,
    AUTOUV_OT_unwrap_classic,
    AUTOUV_OT_unwrap_organic,
    AUTOUV_OT_unwrap_smart,
    AUTOUV_OT_preview_seams,
    AUTOUV_OT_merge_islands,
    AUTOUV_OT_split_selected,
    AUTOUV_OT_redo_selected_island,
    AUTOUV_OT_repack,
    AUTOUV_OT_apply_scale,
    AUTOUV_OT_sync_udim_grid,
    AUTOUV_OT_select_flipped,
    AUTOUV_OT_clear_seams,
    AUTOUV_OT_save_preset,
    AUTOUV_OT_delete_preset,
    AUTOUV_OT_segment_hard_surface,
    AUTOUV_OT_clear_hs_parts,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
