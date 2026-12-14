from __future__ import annotations

from dataclasses import dataclass, field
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

from . import island_picker, uv_viewport_edit

_SEAM_WEIGHT_ATTR = "autouv_seam_weight"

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
class _SeamPaintSession:
    obj_name: str
    prev_mode: str = "OBJECT"
    area_ptr: int = 0
    bvh: Optional[BVHTree] = None
    vert_coords: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    tri_pos: list[tuple[float, float, float]] = field(default_factory=list)
    tri_verts: list[int] = field(default_factory=list)
    tri_cols: list[tuple[float, float, float, float]] = field(default_factory=list)
    stroking: bool = False
    cursor: tuple[float, float] = (0.0, 0.0)
    anchor: tuple[float, float] = (0.0, 0.0)
    mouse_live: tuple[float, float] = (0.0, 0.0)
    inside_window: bool = False
    adjust_mode: Optional[str] = None
    adjust_start_mouse: tuple[float, float] = (0.0, 0.0)
    adjust_orig_val: float = 0.0
    draw_view_handle: object = None
    draw_px_handle: object = None
    finish_requested: bool = False


_PAINT_SESSION: Optional[_SeamPaintSession] = None


def is_seam_paint_active() -> bool:
    return _PAINT_SESSION is not None and not _PAINT_SESSION.finish_requested


def get_vertex_seam_weights(mesh: bpy.types.Mesh) -> np.ndarray:
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return np.zeros((0,), dtype=np.float32)
    attr = mesh.attributes.get(_SEAM_WEIGHT_ATTR)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT" or len(attr.data) != n_verts:
        return np.zeros((n_verts,), dtype=np.float32)
    arr = np.empty(n_verts, dtype=np.float32)
    attr.data.foreach_get("value", arr)
    return np.clip(arr, -1.0, 1.0)


def set_vertex_seam_weights(mesh: bpy.types.Mesh, weights: np.ndarray) -> None:
    n_verts = len(mesh.vertices)
    if n_verts == 0 or len(weights) != n_verts:
        return
    attr = mesh.attributes.get(_SEAM_WEIGHT_ATTR)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT":
        if attr is not None:
            mesh.attributes.remove(attr)
        attr = mesh.attributes.new(name=_SEAM_WEIGHT_ATTR, type="FLOAT", domain="POINT")
    if len(attr.data) != n_verts:
        return
    clipped = np.clip(np.asarray(weights, dtype=np.float32), -1.0, 1.0)
    attr.data.foreach_set("value", clipped.ravel())
    mesh.update()


def has_seam_paint_weights(mesh: bpy.types.Mesh) -> bool:
    w = get_vertex_seam_weights(mesh)
    return len(w) > 0 and float(np.max(np.abs(w))) > 0.02


def extract_edge_seam_weights_from_bm(
    bm: bmesh.types.BMesh,
    vert_map: Optional[dict[int, int]] = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract painted `(pairs[K, 2], values[K])` from BMesh float layer `autouv_seam_weight`."""
    layer = bm.verts.layers.float.get(_SEAM_WEIGHT_ATTR)
    if layer is None:
        return None, None
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    pairs: list[tuple[int, int]] = []
    vals: list[float] = []
    for e in bm.edges:
        v0, v1 = e.verts[0], e.verts[1]
        if vert_map is not None:
            i0 = vert_map.get(v0.index)
            i1 = vert_map.get(v1.index)
            if i0 is None or i1 is None:
                continue
        else:
            i0, i1 = v0.index, v1.index
        w0 = float(v0[layer])
        w1 = float(v1[layer])
        if (w0 < -0.02 and w1 <= 0.02) or (w1 < -0.02 and w0 <= 0.02):
            w = min(w0, w1)
        else:
            w = 0.5 * (w0 + w1)
        if abs(w) > 0.02:
            pairs.append((i0, i1))
            vals.append(max(-1.0, min(1.0, w)))
    if not pairs:
        return None, None
    return np.array(pairs, dtype=np.uint32), np.array(vals, dtype=np.float32)


def clear_seam_weights(obj: bpy.types.Object) -> bool:
    if obj is None or obj.type != "MESH":
        return False
    mesh = obj.data
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.verts.layers.float.get(_SEAM_WEIGHT_ATTR)
        if layer is not None:
            for v in bm.verts:
                v[layer] = 0.0
            bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            return True
        return False
    attr = mesh.attributes.get(_SEAM_WEIGHT_ATTR)
    if attr is not None:
        mesh.attributes.remove(attr)
        mesh.update()
        return True
    return False


def _weight_to_rgba(w: float) -> tuple[float, float, float, float]:
    if w < -0.02:
        a = min(0.68, 0.62 * abs(w))
        return (0.95, 0.14, 0.14, a)
    if w > 0.02:
        a = min(0.68, 0.62 * w)
        return (0.14, 0.92, 0.36, a)
    return (0.0, 0.0, 0.0, 0.0)


def apply_seam_paint_dab(
    obj: bpy.types.Object,
    hit_pos_local,
    radius_3d: float,
    brush_mode: str,
    strength: float,
    weights: Optional[np.ndarray] = None,
    vert_coords: Optional[np.ndarray] = None,
    commit: bool = True,
) -> np.ndarray:
    """Paint `-1.0` (Protect), `+1.0` (Attract), or `0.0` (Erase) smoothly onto nearby mesh vertices."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return np.zeros((0,), dtype=np.float32)

    if vert_coords is None or len(vert_coords) != n_verts:
        coords = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        vert_coords = coords.reshape((n_verts, 3))

    if weights is None or len(weights) != n_verts:
        weights = get_vertex_seam_weights(mesh)

    hit_p = np.asarray(hit_pos_local, dtype=np.float32)
    rad = float(max(radius_3d, 1e-6))
    dists = np.linalg.norm(vert_coords - hit_p[None, :], axis=1)
    mask = dists <= rad
    if np.any(mask):
        idx = np.nonzero(mask)[0]
        t = np.clip(1.0 - dists[idx] / rad, 0.0, 1.0)
        falloff = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        alpha = falloff * float(np.clip(strength, 0.01, 1.0)) * 0.65
        bm_upper = str(brush_mode).upper()
        cur = weights[idx]
        if bm_upper == "PROTECT":
            weights[idx] = np.clip(cur + alpha * (-1.0 - cur), -1.0, 1.0)
        elif bm_upper == "ATTRACT":
            weights[idx] = np.clip(cur + alpha * (1.0 - cur), -1.0, 1.0)
        else:
            weights[idx] = cur * (1.0 - alpha)
        if commit and obj.mode == "OBJECT":
            set_vertex_seam_weights(mesh, weights)
    return weights


def _rebuild_paint_mesh_cache(session: _SeamPaintSession, obj: bpy.types.Object) -> None:
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0 or len(mesh.polygons) == 0:
        session.bvh = None
        session.vert_coords = None
        session.weights = np.zeros((0,), dtype=np.float32)
        session.tri_pos = []
        session.tri_verts = []
        session.tri_cols = []
        return

    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    session.vert_coords = coords.reshape((n_verts, 3))
    session.weights = get_vertex_seam_weights(mesh)

    dims = obj.dimensions
    diag = max(float(max(dims.x, dims.y, dims.z)), 1e-2)
    v_off = diag * 0.0012

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.normal_update()
        session.bvh = BVHTree.FromBMesh(bm)

        tri_pos: list[tuple[float, float, float]] = []
        tri_verts: list[int] = []
        for f in bm.faces:
            loops = f.loops
            if len(loops) < 3:
                continue
            v0 = loops[0].vert
            p0 = v0.co + v0.normal * v_off
            for k in range(1, len(loops) - 1):
                va = loops[k].vert
                vb = loops[k + 1].vert
                pa = va.co + va.normal * v_off
                pb = vb.co + vb.normal * v_off
                tri_pos.extend(((p0.x, p0.y, p0.z), (pa.x, pa.y, pa.z), (pb.x, pb.y, pb.z)))
                tri_verts.extend((v0.index, va.index, vb.index))
        session.tri_pos = tri_pos
        session.tri_verts = tri_verts
    finally:
        bm.free()

    _refresh_paint_tri_colors(session)


def _refresh_paint_tri_colors(session: _SeamPaintSession) -> None:
    if session.weights is None or not session.tri_verts:
        session.tri_cols = []
        return
    w_arr = session.weights
    session.tri_cols = [_weight_to_rgba(float(w_arr[vi])) for vi in session.tri_verts]


def _draw_paint_view_cb() -> None:
    session = _PAINT_SESSION
    if session is None or session.finish_requested or not session.tri_pos or not session.tri_cols:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != session.area_ptr:
        return
    obj = bpy.data.objects.get(session.obj_name)
    if obj is None:
        return

    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    gpu.matrix.push()
    gpu.matrix.multiply_matrix(obj.matrix_world)
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    try:
        batch = batch_for_shader(shader, "TRIS", {"pos": session.tri_pos, "color": session.tri_cols})
        shader.bind()
        batch.draw(shader)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
        gpu.matrix.pop()


def _draw_paint_px_cb() -> None:
    session = _PAINT_SESSION
    if session is None or session.finish_requested:
        return
    ctx = bpy.context
    if ctx.area is None or ctx.area.as_pointer() != session.area_ptr:
        return
    region = ctx.region
    if region is None:
        return
    settings = getattr(ctx.scene, "autouv_settings", None)
    if settings is None:
        return

    scale = max(0.75, float(getattr(ctx.preferences.system, "ui_scale", 1.0)))
    brush = str(settings.seam_paint_brush)
    rad = float(settings.seam_paint_radius)
    strength = float(settings.seam_paint_strength)

    if session.adjust_mode is not None or session.inside_window:
        center_win = session.anchor if session.adjust_mode is not None else session.cursor
        cx = float(center_win[0]) - region.x
        cy = float(center_win[1]) - region.y
        col_map = {
            "PROTECT": (0.95, 0.22, 0.22, 0.94),
            "ATTRACT": (0.20, 0.92, 0.38, 0.94),
            "ERASE": (0.88, 0.90, 0.96, 0.90),
        }
        ring_col = col_map.get(brush, (1.0, 1.0, 1.0, 0.9))

        def _circle_tris(r_out: float, width: float, segs: int = 44):
            r_in = max(0.5, r_out - width)
            pts_o = [(cx + r_out * math.cos(2 * math.pi * i / segs), cy + r_out * math.sin(2 * math.pi * i / segs)) for i in range(segs)]
            pts_i = [(cx + r_in * math.cos(2 * math.pi * i / segs), cy + r_in * math.sin(2 * math.pi * i / segs)) for i in range(segs)]
            tris = []
            for i in range(segs):
                j = (i + 1) % segs
                tris.extend((pts_o[i], pts_o[j], pts_i[j], pts_o[i], pts_i[j], pts_i[i]))
            return tris

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        try:
            batch_o = batch_for_shader(shader, "TRIS", {"pos": _circle_tris(rad, 2.0 * scale)})
            shader.bind()
            shader.uniform_float("color", ring_col)
            batch_o.draw(shader)

            batch_i = batch_for_shader(shader, "TRIS", {"pos": _circle_tris(max(4.0, rad * strength), 1.2 * scale)})
            shader.uniform_float("color", (ring_col[0], ring_col[1], ring_col[2], 0.55 if session.adjust_mode != "STRENGTH" else 0.95))
            batch_i.draw(shader)
        finally:
            gpu.state.blend_set("NONE")

    font_id = 0
    blf.size(font_id, int(11.0 * scale))
    blf.color(font_id, 0.96, 0.97, 1.0, 0.95)
    blf.position(font_id, 18.0 * scale, 18.0 * scale, 0.0)
    blf.draw(
        font_id,
        f"Seam Paint: {brush.title()} | Radius(F): {rad:.0f}px | Strength(Shift+F): {strength:.2f} | 1-3 Brush | Ctrl Erase | C Clear | Esc Exit",
    )


def _cleanup_paint_session(context: Optional[bpy.types.Context]) -> None:
    global _PAINT_SESSION
    session = _PAINT_SESSION
    if session is None:
        return
    _PAINT_SESSION = None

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
    if context is not None and obj is not None and session.prev_mode != "OBJECT":
        try:
            context.view_layer.objects.active = obj
            if obj.mode != session.prev_mode:
                bpy.ops.object.mode_set(mode=session.prev_mode)
        except Exception:
            pass

    if context is not None and getattr(context, "screen", None) is not None:
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class AUTOUV_OT_seam_paint(bpy.types.Operator):
    bl_idname = "uv.autouv_seam_paint"
    bl_label = "Seam Paint Mode"
    bl_description = "Paint Protect (Red) and Attract (Green) seam guidance weights on the 3D mesh before unwrapping"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        global _PAINT_SESSION
        if _PAINT_SESSION is not None:
            _PAINT_SESSION.finish_requested = True
            _cleanup_paint_session(context)
            return {"FINISHED"}

        obj = context.active_object
        if obj is None or obj.type != "MESH" or context.area is None or context.area.type != "VIEW_3D":
            return {"CANCELLED"}

        prev_mode = obj.mode
        if prev_mode == "EDIT":
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            bpy.ops.object.mode_set(mode="OBJECT")
            obj.data.update()
        elif prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        if len(obj.data.polygons) == 0:
            if prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode=prev_mode)
            self.report({"WARNING"}, "Active mesh has no polygons")
            return {"CANCELLED"}

        session = _SeamPaintSession(
            obj_name=obj.name,
            prev_mode=prev_mode,
            area_ptr=context.area.as_pointer(),
        )
        _PAINT_SESSION = session
        _rebuild_paint_mesh_cache(session, obj)

        if not bpy.app.background:
            session.draw_view_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_paint_view_cb, (), "WINDOW", "POST_VIEW"
            )
            session.draw_px_handle = bpy.types.SpaceView3D.draw_handler_add(
                _draw_paint_px_cb, (), "WINDOW", "POST_PIXEL"
            )

        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        self.report({"INFO"}, "Seam Paint active: Paint Red (Protect) / Green (Attract), Esc to exit")
        return {"RUNNING_MODAL"}

    def _dab_at(
        self, context: bpy.types.Context, session: _SeamPaintSession, obj: bpy.types.Object, win_region, rx: float, ry: float, erase: bool
    ) -> None:
        settings = getattr(context.scene, "autouv_settings", None)
        if settings is None or context.region_data is None or session.bvh is None:
            return
        ray_o = view3d_utils.region_2d_to_origin_3d(win_region, context.region_data, (rx, ry))
        ray_d = view3d_utils.region_2d_to_vector_3d(win_region, context.region_data, (rx, ry))
        inv_mw = obj.matrix_world.inverted()
        o_loc = inv_mw @ ray_o
        d_loc = (inv_mw.to_3x3() @ ray_d).normalized()
        loc, _norm, poly_idx, _dist = session.bvh.ray_cast(o_loc, d_loc)
        if poly_idx is None:
            return
        hit_p = np.array((loc.x, loc.y, loc.z), dtype=np.float32)
        rad_3d = uv_viewport_edit._pixel_radius_to_local_3d(
            win_region, context.region_data, obj, hit_p, float(settings.seam_paint_radius)
        )
        b_mode = "ERASE" if erase else str(settings.seam_paint_brush)
        session.weights = apply_seam_paint_dab(
            obj,
            hit_p,
            rad_3d,
            b_mode,
            float(settings.seam_paint_strength),
            weights=session.weights,
            vert_coords=session.vert_coords,
            commit=True,
        )
        _refresh_paint_tri_colors(session)

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        session = _PAINT_SESSION
        if session is None or session.finish_requested:
            _cleanup_paint_session(context)
            return {"FINISHED"}

        obj = bpy.data.objects.get(session.obj_name)
        if obj is None:
            _cleanup_paint_session(context)
            return {"FINISHED"}

        if event.type == "TAB" and event.value == "PRESS":
            session.prev_mode = "EDIT"
            _cleanup_paint_session(context)
            return {"FINISHED"}

        if context.mode != "OBJECT" or obj.mode != "OBJECT":
            session.prev_mode = obj.mode
            _cleanup_paint_session(context)
            return {"FINISHED"}

        settings = getattr(context.scene, "autouv_settings", None)
        area = context.area

        if session.adjust_mode is not None:
            session.mouse_live = (float(event.mouse_x), float(event.mouse_y))
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                if settings is not None:
                    if session.adjust_mode == "RADIUS":
                        settings.seam_paint_radius = session.adjust_orig_val
                    else:
                        settings.seam_paint_strength = session.adjust_orig_val
                session.adjust_mode = None
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                session.adjust_mode = None
                session.cursor = (float(event.mouse_x), float(event.mouse_y))
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "MOUSEMOVE" and settings is not None:
                new_val = uv_viewport_edit.compute_anchored_brush_adjust(
                    session.adjust_mode,
                    session.adjust_start_mouse,
                    (float(event.mouse_x), float(event.mouse_y)),
                    session.adjust_orig_val,
                )
                if session.adjust_mode == "RADIUS":
                    settings.seam_paint_radius = max(12.0, min(300.0, new_val))
                else:
                    settings.seam_paint_strength = max(0.05, min(1.0, new_val))
                if area is not None:
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            return {"RUNNING_MODAL"}

        if island_picker._is_mouse_in_chrome_or_other_area(
            context, session.area_ptr, event.mouse_x, event.mouse_y
        ):
            session.inside_window = False
            if area is not None:
                area.tag_redraw()
            return {"PASS_THROUGH"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            _cleanup_paint_session(context)
            return {"FINISHED"}

        if event.type in _NAV_EVENTS or (event.alt and event.type == "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}

        if area is None or area.type != "VIEW_3D":
            return {"PASS_THROUGH"}
        win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
        if win_region is None or context.region_data is None:
            return {"PASS_THROUGH"}

        session.cursor = (float(event.mouse_x), float(event.mouse_y))
        session.mouse_live = session.cursor
        session.inside_window = True
        rx = float(event.mouse_x - win_region.x)
        ry = float(event.mouse_y - win_region.y)

        if event.value == "PRESS" and settings is not None:
            if event.type in {"ONE", "NUMPAD_1"}:
                settings.seam_paint_brush = "PROTECT"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"TWO", "NUMPAD_2"}:
                settings.seam_paint_brush = "ATTRACT"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type in {"THREE", "NUMPAD_3"}:
                settings.seam_paint_brush = "ERASE"
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "C":
                clear_seam_weights(obj)
                session.weights = np.zeros((len(obj.data.vertices),), dtype=np.float32)
                _refresh_paint_tri_colors(session)
                area.tag_redraw()
                return {"RUNNING_MODAL"}
            if event.type == "F":
                pos = (float(event.mouse_x), float(event.mouse_y))
                session.anchor = pos
                session.adjust_start_mouse = pos
                session.mouse_live = pos
                if event.shift:
                    session.adjust_mode = "STRENGTH"
                    session.adjust_orig_val = float(settings.seam_paint_strength)
                else:
                    session.adjust_mode = "RADIUS"
                    session.adjust_orig_val = float(settings.seam_paint_radius)
                area.tag_redraw()
                return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            session.stroking = True
            self._dab_at(context, session, obj, win_region, rx, ry, bool(event.ctrl))
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            session.stroking = False
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE":
            if session.stroking:
                self._dab_at(context, session, obj, win_region, rx, ry, bool(event.ctrl))
            area.tag_redraw()
            return {"RUNNING_MODAL"}

        return {"PASS_THROUGH"}


class AUTOUV_OT_clear_seam_paint(bpy.types.Operator):
    bl_idname = "uv.autouv_clear_seam_paint"
    bl_label = "Clear Seam Paint"
    bl_description = "Clear all painted Protect (Red) and Attract (Green) seam guidance weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        cleared = clear_seam_weights(obj)
        if _PAINT_SESSION is not None and obj is not None and _PAINT_SESSION.obj_name == obj.name:
            _PAINT_SESSION.weights = np.zeros((len(obj.data.vertices),), dtype=np.float32)
            _refresh_paint_tri_colors(_PAINT_SESSION)
        if context.area is not None:
            context.area.tag_redraw()
        self.report({"INFO"}, "Cleared painted seam guidance" if cleared else "No painted seam guidance found")
        return {"FINISHED"}


_CLASSES = (
    AUTOUV_OT_seam_paint,
    AUTOUV_OT_clear_seam_paint,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    if _PAINT_SESSION is not None:
        _cleanup_paint_session(getattr(bpy, "context", None))
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
