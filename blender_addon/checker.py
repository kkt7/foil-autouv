from __future__ import annotations

import json

import bpy

_BACKUP_PROP = "_autouv_checker_backup"
_IMAGE_PREFIX = "AutoUV_Checker_"
_MAT_PREFIX = "AutoUV_Checker_Mat_"


def _target_mesh_objects(context: bpy.types.Context) -> list[bpy.types.Object]:
    active = context.active_object
    if active is not None and active.type == "MESH" and active.mode == "EDIT":
        return [active]
    selected = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not selected and active is not None and active.type == "MESH":
        selected = [active]
    return selected


def is_checker_active(context: bpy.types.Context) -> bool:
    return any(_BACKUP_PROP in obj for obj in _target_mesh_objects(context))


def _get_or_create_checker_material(resolution: int) -> bpy.types.Material:
    img_name = f"{_IMAGE_PREFIX}{resolution}"
    img = bpy.data.images.get(img_name)
    if img is None or img.size[0] != resolution or img.size[1] != resolution:
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(img_name, width=resolution, height=resolution)
        img.generated_type = "COLOR_GRID"
        img.generated_width = resolution
        img.generated_height = resolution

    mat_name = f"{_MAT_PREFIX}{resolution}"
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.location = (-280, 0)
    tex_node.image = img
    coord_node = nt.nodes.new("ShaderNodeTexCoord")
    coord_node.location = (-500, 0)

    nt.links.new(coord_node.outputs["UV"], tex_node.inputs["Vector"])
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def _cleanup_unused_checker_assets() -> None:
    for mat in list(bpy.data.materials):
        if mat.name.startswith(_MAT_PREFIX) and mat.users == 0:
            bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        if img.name.startswith(_IMAGE_PREFIX) and img.users == 0:
            bpy.data.images.remove(img)


def _set_view3d_material_shading(context: bpy.types.Context) -> None:
    screen = getattr(context, "screen", None)
    if screen is None:
        return
    for area in screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
            area.tag_redraw()


def set_checker_active(
    context: bpy.types.Context, enabled: bool, resolution: int | None = None
) -> tuple[bool, str]:
    """Non-destructively enable (`True`) or disable (`False`) the UV checker and update shading."""
    targets = _target_mesh_objects(context)
    if not targets:
        return False, "No mesh objects selected"

    if resolution is None:
        settings = getattr(context.scene, "autouv_settings", None)
        resolution = int(settings.resolution) if settings is not None else 1024

    active = context.active_object
    prev_mode = active.mode if active is not None else "OBJECT"
    if active is not None and prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    try:
        if not enabled:
            restored = 0
            for obj in targets:
                raw = obj.get(_BACKUP_PROP)
                if not raw:
                    continue
                data = json.loads(raw)
                mesh = obj.data
                mesh.materials.clear()
                for mat_name in data.get("mats", []):
                    mesh.materials.append(bpy.data.materials.get(mat_name) if mat_name else None)
                indices = data.get("indices", [])
                if len(indices) == len(mesh.polygons):
                    mesh.polygons.foreach_set("material_index", indices)
                del obj[_BACKUP_PROP]
                mesh.update()
                restored += 1
            _cleanup_unused_checker_assets()
            return True, f"Restored original materials on {restored} object(s)"

        checker_mat = _get_or_create_checker_material(resolution)
        applied = 0
        for obj in targets:
            mesh = obj.data
            if _BACKUP_PROP not in obj:
                orig_mats = [m.name if m is not None else "" for m in mesh.materials]
                orig_indices = [0] * len(mesh.polygons)
                if mesh.polygons:
                    mesh.polygons.foreach_get("material_index", orig_indices)
                obj[_BACKUP_PROP] = json.dumps({"mats": orig_mats, "indices": orig_indices})

            mesh.materials.clear()
            mesh.materials.append(checker_mat)
            if mesh.polygons:
                mesh.polygons.foreach_set("material_index", [0] * len(mesh.polygons))
            mesh.update()
            applied += 1

        _set_view3d_material_shading(context)
        return True, f"Applied {resolution}px UV checker to {applied} object(s)"
    finally:
        if active is not None and prev_mode != "OBJECT" and active.name in bpy.data.objects:
            context.view_layer.objects.active = active
            bpy.ops.object.mode_set(mode=prev_mode)


class AUTOUV_OT_toggle_checker(bpy.types.Operator):
    bl_idname = "uv.autouv_toggle_checker"
    bl_label = "Toggle UV Checker"
    bl_description = "Non-destructively apply or remove a resolution-matched UV checker grid material"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(_target_mesh_objects(context)) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        ok, msg = set_checker_active(context, not is_checker_active(context))
        self.report({"INFO"} if ok else {"WARNING"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


def register() -> None:
    bpy.utils.register_class(AUTOUV_OT_toggle_checker)


def unregister() -> None:
    if getattr(AUTOUV_OT_toggle_checker, "is_registered", False):
        bpy.utils.unregister_class(AUTOUV_OT_toggle_checker)
