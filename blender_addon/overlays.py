from __future__ import annotations

from collections import deque
import json
import math

import bmesh
import bpy
import numpy as np

_PARTS_ATTR = "AutoUV_Parts"
_DISTORTION_ATTR = "AutoUV_Distortion"
_HS_PARTS_ATTR = "AutoUV_HS_Parts"
_HS_PART_FACE_ATTR = "autouv_hs_part"
_SHADING_BACKUP_KEY = "_autouv_overlay_backup"
_SEAM_EPS = 1e-4


def _target_mesh_objects(context: bpy.types.Context) -> list[bpy.types.Object]:
    active = context.active_object
    if active is not None and active.type == "MESH" and active.mode == "EDIT":
        return [active]
    objs = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not objs and active is not None and active.type == "MESH":
        objs = [active]
    return objs


def is_distortion_active(context: bpy.types.Context) -> bool:
    for obj in _target_mesh_objects(context):
        if _DISTORTION_ATTR in obj.data.color_attributes:
            if obj.data.color_attributes.active_color_name == _DISTORTION_ATTR:
                return True
    return False


def is_parts_active(context: bpy.types.Context) -> bool:
    for obj in _target_mesh_objects(context):
        if _PARTS_ATTR in obj.data.color_attributes:
            if obj.data.color_attributes.active_color_name == _PARTS_ATTR:
                return True
    return False


def is_hs_parts_active(context: bpy.types.Context) -> bool:
    for obj in _target_mesh_objects(context):
        if _HS_PARTS_ATTR in obj.data.color_attributes:
            if obj.data.color_attributes.active_color_name == _HS_PARTS_ATTR:
                return True
    return False


def is_obj_hs_parts_active(obj: bpy.types.Object) -> bool:
    if obj is None or obj.type != "MESH":
        return False
    mesh = obj.data
    return _HS_PARTS_ATTR in mesh.color_attributes and mesh.color_attributes.active_color_name == _HS_PARTS_ATTR


def extract_hs_part_boundary_seams(
    bm: bmesh.types.BMesh, vert_map: dict[int, int] | None = None
) -> np.ndarray | None:
    """Return `(S, 2)` uint32 vertex pairs along edges separating different `autouv_hs_part` face IDs."""
    layer = bm.faces.layers.int.get(_HS_PART_FACE_ATTR)
    if layer is None:
        return None
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    pairs: list[tuple[int, int]] = []
    for e in bm.edges:
        if len(e.link_faces) != 2:
            continue
        p0 = int(e.link_faces[0][layer])
        p1 = int(e.link_faces[1][layer])
        if p0 == p1:
            continue
        va, vb = e.verts[0].index, e.verts[1].index
        if vert_map is not None:
            va = vert_map.get(va)
            vb = vert_map.get(vb)
            if va is None or vb is None:
                continue
        pairs.append((va, vb))
    if not pairs:
        return None
    return np.array(pairs, dtype=np.uint32)


def apply_hs_parts_overlay(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    face_parts: np.ndarray,
    part_count: int,
) -> None:
    """Store `autouv_hs_part` face IDs, mark part boundary seams, and color-code parts in viewport."""
    from . import island_picker

    mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys == 0 or len(face_parts) != n_polys:
        return

    _save_and_set_viewport_attribute_shading(context, [obj])

    prev_mode = obj.mode
    if prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    try:
        # Persist integer part IDs on FACE domain
        p_attr = mesh.attributes.get(_HS_PART_FACE_ATTR)
        if p_attr is None or p_attr.domain != "FACE" or p_attr.data_type != "INT":
            if p_attr is not None:
                mesh.attributes.remove(p_attr)
            p_attr = mesh.attributes.new(name=_HS_PART_FACE_ATTR, type="INT", domain="FACE")
        p_attr.data.foreach_set("value", np.asarray(face_parts, dtype=np.int32))

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.index_update()

            f2p = {fi: int(face_parts[fi]) for fi in range(n_polys)}
            n_parts = max(1, int(part_count), max(f2p.values(), default=0) + 1)
            parts_list: list[list[int]] = [[] for _ in range(n_parts)]
            for fi, pid in f2p.items():
                parts_list[pid].append(fi)

            for e in bm.edges:
                if len(e.link_faces) == 2:
                    e.seam = f2p[e.link_faces[0].index] != f2p[e.link_faces[1].index]
                else:
                    e.seam = False
            bm.to_mesh(mesh)

            colors = island_picker.assign_island_graph_colors(bm, parts_list, f2p)
        finally:
            bm.free()

        n_polys = len(mesh.polygons)
        poly_loop_starts = np.empty(n_polys, dtype=np.int32)
        poly_loop_totals = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", poly_loop_starts)
        mesh.polygons.foreach_get("loop_total", poly_loop_totals)

        loop_colors = np.zeros((len(mesh.loops), 4), dtype=np.float32)
        for pid, faces in enumerate(parts_list):
            col = colors[pid] if pid < len(colors) else (0.7, 0.7, 0.7, 1.0)
            for fi in faces:
                s = int(poly_loop_starts[fi])
                t = int(poly_loop_totals[fi])
                loop_colors[s : s + t] = col

        _write_corner_color_attribute(mesh, _HS_PARTS_ATTR, loop_colors)
    finally:
        if prev_mode != "OBJECT" and obj.name in bpy.data.objects:
            context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode=prev_mode)


def clear_hs_parts_overlay(context: bpy.types.Context, objs: list[bpy.types.Object]) -> None:
    if not objs:
        return
    active = context.active_object
    prev_mode = active.mode if active is not None else "OBJECT"
    if active is not None and prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        for obj in objs:
            mesh = obj.data
            for name in (_HS_PARTS_ATTR,):
                attr = mesh.color_attributes.get(name)
                if attr is not None:
                    mesh.color_attributes.remove(attr)
            f_attr = mesh.attributes.get(_HS_PART_FACE_ATTR)
            if f_attr is not None:
                mesh.attributes.remove(f_attr)
        _restore_viewport_shading(context, objs)
    finally:
        if active is not None and prev_mode != "OBJECT" and active.name in bpy.data.objects:
            context.view_layer.objects.active = active
            bpy.ops.object.mode_set(mode=prev_mode)


def _save_and_set_viewport_attribute_shading(context: bpy.types.Context, objs: list[bpy.types.Object]) -> None:
    if context.screen is None:
        return
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    if _SHADING_BACKUP_KEY not in context.scene:
                        context.scene[_SHADING_BACKUP_KEY] = json.dumps({
                            "type": space.shading.type,
                            "color_type": space.shading.color_type,
                        })
                    if space.shading.type not in ("SOLID", "WIREFRAME"):
                        space.shading.type = "SOLID"
                    space.shading.color_type = "VERTEX"

    for obj in objs:
        mesh = obj.data
        if _SHADING_BACKUP_KEY not in obj:
            obj[_SHADING_BACKUP_KEY] = mesh.color_attributes.active_color_name or ""


def _restore_viewport_shading(context: bpy.types.Context, objs: list[bpy.types.Object], set_uv_stretch: bool | None = None) -> None:
    for obj in objs:
        mesh = obj.data
        prev_attr = obj.get(_SHADING_BACKUP_KEY)
        if prev_attr is not None:
            if prev_attr and prev_attr in mesh.color_attributes:
                mesh.color_attributes.active_color_name = prev_attr
            del obj[_SHADING_BACKUP_KEY]
        for attr_name in (_PARTS_ATTR, _DISTORTION_ATTR, _HS_PARTS_ATTR):
            attr = mesh.color_attributes.get(attr_name)
            if attr is not None:
                mesh.color_attributes.remove(attr)

    if context.screen is not None:
        raw = context.scene.get(_SHADING_BACKUP_KEY)
        if raw:
            data = json.loads(raw)
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            space.shading.type = data.get("type", "SOLID")
                            space.shading.color_type = data.get("color_type", "MATERIAL")
            del context.scene[_SHADING_BACKUP_KEY]

        if set_uv_stretch is not None:
            for area in context.screen.areas:
                if area.type == "IMAGE_EDITOR":
                    for space in area.spaces:
                        if space.type == "IMAGE_EDITOR" and hasattr(space, "uv_editor"):
                            space.uv_editor.show_stretch = set_uv_stretch


def _hsv_to_rgba(h: float, s: float, v: float) -> tuple[float, float, float, float]:
    h = h % 1.0
    k = int(h * 6.0)
    f = h * 6.0 - k
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r, g, b = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[k % 6]
    return (r, g, b, 1.0)


def _stretch_ramp_color(stretch: float) -> tuple[float, float, float, float]:
    # 1.0 -> green, 1.5 -> yellow, 2.5+ -> red
    t = max(0.0, min(1.0, (stretch - 1.0) / 1.5))
    if t <= 0.35:
        u = t / 0.35
        return (0.12 + 0.83 * u, 0.82 + 0.05 * u, 0.25 * (1.0 - u), 1.0)
    u = (t - 0.35) / 0.65
    return (0.95, 0.87 * (1.0 - u) + 0.12 * u, 0.10, 1.0)


def _compute_uv_islands_from_bmesh(bm: bmesh.types.BMesh, uv_layer: bmesh.types.BMLayerItem) -> list[list[bmesh.types.BMFace]]:
    bm.faces.ensure_lookup_table()
    vis = [False] * len(bm.faces)
    islands: list[list[bmesh.types.BMFace]] = []
    for f in bm.faces:
        if vis[f.index]:
            continue
        vis[f.index] = True
        q = deque([f])
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                if len(e.link_faces) != 2:
                    continue
                l0, l1 = e.link_loops[0], e.link_loops[1]
                v0, v1 = e.verts[0], e.verts[1]
                ua = {l0.vert: l0[uv_layer].uv, l0.link_loop_next.vert: l0.link_loop_next[uv_layer].uv}
                ub = {l1.vert: l1[uv_layer].uv, l1.link_loop_next.vert: l1.link_loop_next[uv_layer].uv}
                if v0 not in ua or v0 not in ub or v1 not in ua or v1 not in ub:
                    continue
                if (ua[v0] - ub[v0]).length > _SEAM_EPS or (ua[v1] - ub[v1]).length > _SEAM_EPS:
                    continue
                nxt = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
                if not vis[nxt.index]:
                    vis[nxt.index] = True
                    q.append(nxt)
        islands.append(comp)
    return islands


def _write_corner_color_attribute(mesh: bpy.types.Mesh, attr_name: str, loop_rgba: np.ndarray) -> None:
    attr = mesh.color_attributes.get(attr_name)
    if attr is None or attr.domain != "CORNER" or attr.data_type != "BYTE_COLOR":
        if attr is not None:
            mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(name=attr_name, type="BYTE_COLOR", domain="CORNER")
    attr.data.foreach_set("color_srgb", loop_rgba.ravel())
    mesh.color_attributes.active_color_name = attr_name
    mesh.update()


class AUTOUV_OT_toggle_parts(bpy.types.Operator):
    bl_idname = "uv.autouv_toggle_parts"
    bl_label = "Show Parts"
    bl_description = "Color each UV island on the 3D viewport mesh to inspect part separation"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        if not targets:
            return {"CANCELLED"}

        active = context.active_object
        prev_mode = active.mode if active is not None else "OBJECT"
        if active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            if is_parts_active(context):
                _restore_viewport_shading(context, targets)
                self.report({"INFO"}, "Hid UV parts overlay")
                return {"FINISHED"}

            _save_and_set_viewport_attribute_shading(context, targets)
            for obj_idx, obj in enumerate(targets):
                mesh = obj.data
                if len(mesh.polygons) == 0 or not mesh.uv_layers:
                    continue
                bm = bmesh.new()
                bm.from_mesh(mesh)
                uv_layer = bm.loops.layers.uv.active
                islands = _compute_uv_islands_from_bmesh(bm, uv_layer)

                loop_colors = np.zeros((len(mesh.loops), 4), dtype=np.float32)
                for isl_idx, comp in enumerate(islands):
                    col = _hsv_to_rgba(
                        ((obj_idx * 7 + isl_idx) * 0.618033988749895) % 1.0,
                        0.72,
                        0.92,
                    )
                    for face in comp:
                        for loop in face.loops:
                            loop_colors[loop.index] = col
                bm.free()
                _write_corner_color_attribute(mesh, _PARTS_ATTR, loop_colors)

            self.report({"INFO"}, "Displayed UV island parts in viewport")
        finally:
            if active is not None and prev_mode != "OBJECT" and active.name in bpy.data.objects:
                context.view_layer.objects.active = active
                bpy.ops.object.mode_set(mode=prev_mode)

        return {"FINISHED"}


class AUTOUV_OT_toggle_distortion(bpy.types.Operator):
    bl_idname = "uv.autouv_toggle_distortion"
    bl_label = "Show Distortion"
    bl_description = "Visualize UV stretch on the 3D mesh and toggle Blender UV Editor stretch overlay"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        targets = _target_mesh_objects(context)
        if not targets:
            return {"CANCELLED"}

        active = context.active_object
        prev_mode = active.mode if active is not None else "OBJECT"
        if active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            if is_distortion_active(context):
                _restore_viewport_shading(context, targets, set_uv_stretch=False)
                self.report({"INFO"}, "Hid UV distortion overlay")
                return {"FINISHED"}

            _save_and_set_viewport_attribute_shading(context, targets)
            if context.screen is not None:
                for area in context.screen.areas:
                    if area.type == "IMAGE_EDITOR":
                        for space in area.spaces:
                            if space.type == "IMAGE_EDITOR" and hasattr(space, "uv_editor"):
                                space.uv_editor.show_stretch = True
                                space.uv_editor.display_stretch_type = "AREA"

            for obj in targets:
                mesh = obj.data
                if len(mesh.polygons) == 0 or not mesh.uv_layers:
                    continue
                bm = bmesh.new()
                bm.from_mesh(mesh)
                bm.faces.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.active
                loop_tris = bm.calc_loop_triangles()

                face_area3 = np.zeros(len(bm.faces), dtype=np.float64)
                face_area2 = np.zeros(len(bm.faces), dtype=np.float64)
                tot3 = 0.0
                tot2 = 0.0
                for l0, l1, l2 in loop_tris:
                    fi = l0.face.index
                    e1 = l1.vert.co - l0.vert.co
                    e2 = l2.vert.co - l0.vert.co
                    a3 = 0.5 * e1.cross(e2).length
                    u0 = l0[uv_layer].uv
                    u1 = l1[uv_layer].uv
                    u2 = l2[uv_layer].uv
                    a2 = 0.5 * abs((u1.x - u0.x) * (u2.y - u0.y) - (u2.x - u0.x) * (u1.y - u0.y))
                    face_area3[fi] += a3
                    face_area2[fi] += a2
                    tot3 += a3
                    tot2 += a2

                global_ratio = math.sqrt(max(tot3, 1e-12) / max(tot2, 1e-12)) if tot2 > 1e-12 else 1.0
                loop_colors = np.zeros((len(mesh.loops), 4), dtype=np.float32)

                for face in bm.faces:
                    fi = face.index
                    a3 = face_area3[fi]
                    a2 = face_area2[fi] * (global_ratio * global_ratio)
                    if a3 <= 1e-12:
                        stretch = 1.0
                    elif a2 <= 1e-12:
                        stretch = 3.0
                    else:
                        r = math.sqrt(a2 / a3)
                        stretch = max(r, 1.0 / max(r, 1e-6))
                    col = _stretch_ramp_color(stretch)
                    for loop in face.loops:
                        loop_colors[loop.index] = col

                bm.free()
                _write_corner_color_attribute(mesh, _DISTORTION_ATTR, loop_colors)

            self.report({"INFO"}, "Displayed UV stretch distortion overlay")
        finally:
            if active is not None and prev_mode != "OBJECT" and active.name in bpy.data.objects:
                context.view_layer.objects.active = active
                bpy.ops.object.mode_set(mode=prev_mode)

        return {"FINISHED"}


_CLASSES = (
    AUTOUV_OT_toggle_parts,
    AUTOUV_OT_toggle_distortion,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
