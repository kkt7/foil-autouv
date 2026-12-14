from __future__ import annotations

import bpy

from . import checker, island_picker, overlays, seam_paint, uv_viewport_edit
from .operators import (
    AUTOUV_OT_apply_scale,
    AUTOUV_OT_clear_hs_parts,
    AUTOUV_OT_clear_seams,
    AUTOUV_OT_delete_preset,
    AUTOUV_OT_merge_islands,
    AUTOUV_OT_preview_seams,
    AUTOUV_OT_redo_selected_island,
    AUTOUV_OT_repack,
    AUTOUV_OT_save_preset,
    AUTOUV_OT_segment_hard_surface,
    AUTOUV_OT_select_flipped,
    AUTOUV_OT_split_selected,
    AUTOUV_OT_sync_udim_grid,
    AUTOUV_OT_unwrap,
    _target_mesh_objects,
)
from .properties import sync_operator_from_settings


def has_non_uniform_scale(context: bpy.types.Context) -> bool:
    for obj in _target_mesh_objects(context):
        sx, sy, sz = obj.scale
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            return True
        if max(sx, sy, sz) - min(sx, sy, sz) > 1e-4:
            return True
    return False


def _draw_autouv_ui(layout: bpy.types.Layout, context: bpy.types.Context, space_tag: str) -> None:
    settings = getattr(context.scene, "autouv_settings", None)
    if settings is None:
        return

    # 1. Non-Uniform Scale Warning Card
    if has_non_uniform_scale(context):
        warn_box = layout.box()
        warn_col = warn_box.column(align=True)
        warn_col.alert = True
        warn_col.label(text="Non-uniform object scale detected", icon="ERROR")
        warn_col.operator(AUTOUV_OT_apply_scale.bl_idname, text="Apply Scale", icon="OBJECT_ORIGIN")

    # 2. Hero Action Card (Primary Unwrap + Engine Mode Pills + Preview Seams + Preset)
    hero_box = layout.box()
    hero_col = hero_box.column(align=True)

    primary_row = hero_col.row(align=True)
    primary_row.scale_y = 1.6
    op = primary_row.operator(AUTOUV_OT_unwrap.bl_idname, text="Unwrap Current", icon="UV")
    sync_operator_from_settings(op, settings)

    hero_col.separator(factor=0.5)
    mode_row = hero_col.row(align=True)
    mode_row.scale_y = 1.15
    mode_row.prop(settings, "engine_mode", expand=True)

    hero_col.separator(factor=0.4)
    hero_col.operator(AUTOUV_OT_preview_seams.bl_idname, text="Preview Seams", icon="EDGESEL")

    hero_col.separator(factor=0.4)
    preset_row = hero_col.row(align=True)
    preset_sub = preset_row.row(align=True)
    preset_sub.use_property_split = True
    preset_sub.use_property_decorate = False
    preset_sub.prop(settings, "preset")
    save_op = preset_row.operator(AUTOUV_OT_save_preset.bl_idname, text="", icon="ADD")
    del_enabled = str(settings.preset).startswith("USER:")
    if del_enabled:
        preset_row.operator(AUTOUV_OT_delete_preset.bl_idname, text="", icon="TRASH")

    # 3. Active Island Picker Override Card (responsive during viewport picking)
    if space_tag == "v3d" and island_picker.is_picker_active():
        summary = island_picker.get_picker_summary()
        pick_box = layout.box()
        p_col = pick_box.column(align=True)

        exit_row = p_col.row(align=True)
        exit_row.alert = True
        exit_row.scale_y = 1.35
        exit_row.operator(
            island_picker.AUTOUV_OT_picker_finish.bl_idname,
            text="Exit Pick Mode",
            icon="CANCEL",
        )

        p_col.separator(factor=0.4)
        hid_txt = f" ({summary['hidden_islands']} hidden)" if summary.get("hidden_islands", 0) > 0 else ""
        p_col.label(
            text=f"Picking Islands ({summary['picked_islands']} / {summary['total_islands']}){hid_txt}",
            icon="EYEDROPPER",
        )
        sel_row = p_col.row(align=True)
        sel_row.prop(settings, "picker_select_mode", expand=True)
        p_col.label(text="LMB Replace • Shift Toggle • A/Alt+A • Ctrl+I • H/Alt+H", icon="INFO")
        p_col.label(text="B Box • C Circle • Ctrl+RMB Lasso • J Join • X Split • T Straighten", icon="KEYINGSET")

        p_col.separator(factor=0.4)
        join_row = p_col.row(align=True)
        join_row.scale_y = 1.3
        join_row.operator(island_picker.AUTOUV_OT_picker_join.bl_idname, text="Join Selected", icon="AUTOMERGE_ON")

        p_col.separator(factor=0.4)
        split_row = p_col.row(align=True)
        split_row.scale_y = 1.15
        split_row.operator(island_picker.AUTOUV_OT_picker_split.bl_idname, text="Split Selected", icon="MOD_EXPLODE")
        split_row.prop(settings, "picker_split_count", text="")
        split_opts = p_col.column(align=True)
        split_opts.use_property_split = True
        split_opts.use_property_decorate = False
        split_opts.prop(settings, "split_balance", slider=True)
        split_opts.prop(settings, "split_ratio", slider=True)
        split_opts.prop(settings, "split_direction")
        p_col.operator(island_picker.AUTOUV_OT_two_point_cut.bl_idname, text="2-Point Loop Cut", icon="EDGESEL")

        p_col.separator(factor=0.4)
        str_row = p_col.row(align=True)
        str_row.scale_y = 1.15
        str_row.operator(
            island_picker.AUTOUV_OT_picker_straighten.bl_idname,
            text="Straighten Selected",
            icon="MOD_SIMPLIFY",
        )

        p_col.separator(factor=0.4)
        re_box = p_col.box()
        re_col = re_box.column(align=True)
        re_col.label(text="Unwrap These Again", icon="FILE_REFRESH")
        re_pill = re_col.row(align=True)
        re_pill.prop(settings, "picker_unwrap_mode", expand=True)
        re_col.operator(island_picker.AUTOUV_OT_picker_unwrap.bl_idname, text="Unwrap Selected", icon="UV")

        p_col.separator(factor=0.4)
        p_col.operator(island_picker.AUTOUV_OT_picker_clear.bl_idname, text="Clear Picked", icon="X")

    # 4. Compact Telemetry Card
    if settings.has_stats:
        stats_box = layout.box()
        stats_grid = stats_box.grid_flow(columns=2, even_columns=True, align=True)
        stats_grid.label(text=f"Islands: {settings.last_islands}", icon="UV_ISLANDSEL")
        stats_grid.label(text=f"Coverage: {settings.last_coverage_pct:.1f}%", icon="TEXTURE")
        stats_grid.label(text=f"UDIMs: {settings.last_udims_used}", icon="UV_DATA")
        stats_grid.label(text=f"Time: {settings.last_runtime_ms:.1f} ms", icon="TIME")
        dist_row = stats_box.row(align=True)
        dist_row.label(
            text=f"Distortion: {settings.last_pct_over_1_5x:.1f}% >1.5x | Worst: {settings.last_max_stretch:.2f}x",
            icon="INFO",
        )

    # 5. 3D UV Edit & Sculpt Section
    if space_tag == "v3d":
        hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_uv_edit", default_closed=False)
        hdr.label(text="3D UV Edit", icon="BRUSH_DATA")
        if body is not None:
            uv_edit_on = uv_viewport_edit.is_uv_edit_active()
            sculpt_on = uv_viewport_edit.is_sculpt_active()

            card = body.box()
            sub = card.column(align=True)
            tog_row = sub.row(align=True)
            tog_row.scale_y = 1.3
            tog_row.operator(
                uv_viewport_edit.AUTOUV_OT_toggle_uv_edit.bl_idname,
                text="Exit 3D UV Edit" if uv_edit_on else "Enter 3D UV Edit",
                icon="CHECKMARK" if uv_edit_on else "VIEW3D",
                depress=uv_edit_on,
            )
            if uv_edit_on:
                sub.label(text="G Move • R Rotate • S Scale (UV Only)", icon="INFO")
            checker_v3d_on = checker.is_checker_active(context)
            sub.operator(
                checker.AUTOUV_OT_toggle_checker.bl_idname,
                text="Remove UV Checker" if checker_v3d_on else "UV Checker",
                icon="CHECKBOX_HLT" if checker_v3d_on else "UV_SYNC_SELECT",
                depress=checker_v3d_on,
            )

            sub.separator(factor=0.5)
            brush_box = sub.box()
            bcol = brush_box.column(align=True)
            bcol.use_property_split = True
            bcol.use_property_decorate = False
            bcol.label(text="3D UV Brushes", icon="SCULPTMODE_HLT")
            pill_row = bcol.row(align=True)
            pill_row.prop(settings, "uv_brush_type", expand=True)
            bcol.separator(factor=0.3)
            s_row = bcol.row(align=True)
            s_row.scale_y = 1.2
            s_row.operator(
                uv_viewport_edit.AUTOUV_OT_viewport_sculpt.bl_idname,
                text="Stop Brush Mode (Esc)" if sculpt_on else "Start 3D UV Brush",
                icon="BRUSH_DATA",
                depress=sculpt_on,
            )
            bcol.prop(settings, "uv_brush_radius", slider=True)
            bcol.prop(settings, "uv_brush_strength", slider=True)
            bcol.prop(settings, "uv_brush_pin_borders")

            sub.separator(factor=0.4)
            tr_box = sub.box()
            tcol = tr_box.column(align=True)
            tcol.use_property_split = True
            tcol.use_property_decorate = False
            tcol.label(text="3D UV Transform (Edit Mode)", icon="ORIENTATION_LOCAL")
            tool_row = tcol.row(align=True)
            tool_row.prop(settings, "uv_transform_tool", expand=True)
            tcol.separator(factor=0.3)
            op_row = tcol.row(align=True)
            op_g = op_row.operator(uv_viewport_edit.AUTOUV_OT_viewport_transform.bl_idname, text="Move (G)", icon="CON_LOCLIMIT")
            op_g.mode = "TRANSLATE"
            op_r = op_row.operator(uv_viewport_edit.AUTOUV_OT_viewport_transform.bl_idname, text="Rotate (R)", icon="CON_ROTLIMIT")
            op_r.mode = "ROTATE"
            op_s = op_row.operator(uv_viewport_edit.AUTOUV_OT_viewport_transform.bl_idname, text="Scale (S)", icon="CON_SIZELIMIT")
            op_s.mode = "SCALE"
            tcol.prop(settings, "uv_prop_enabled")
            if settings.uv_prop_enabled:
                tcol.prop(settings, "uv_prop_size")
                tcol.prop(settings, "uv_prop_falloff")

    # 6. Parts Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_parts", default_closed=False)
    hdr.label(text="Parts", icon="UV_ISLANDSEL")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        if space_tag == "v3d":
            pick_row = sub.row(align=True)
            pick_row.scale_y = 1.25
            pick_row.operator(
                island_picker.AUTOUV_OT_pick_islands.bl_idname,
                text="Pick Islands On Model",
                icon="EYEDROPPER",
                depress=island_picker.is_picker_active(),
            )

        parts_on = overlays.is_parts_active(context)
        sub.operator(
            overlays.AUTOUV_OT_toggle_parts.bl_idname,
            text="Hide Parts" if parts_on else "Show Parts",
            icon="FACE_MAPS",
            depress=parts_on,
        )

        sub.separator(factor=0.4)
        sub.prop(settings, "enable_hard_surface_segmentation")
        hs_active = overlays.is_hs_parts_active(context)
        hs_row = sub.row(align=True)
        hs_row.operator(
            AUTOUV_OT_segment_hard_surface.bl_idname,
            text="Segment Hard-Surface Parts",
            icon="MOD_EDGESPLIT",
            depress=hs_active,
        )
        if hs_active:
            hs_row.operator(AUTOUV_OT_clear_hs_parts.bl_idname, text="", icon="X")

        sub.separator(factor=0.4)
        sub.prop(settings, "target_islands", slider=True)
        sub.prop(settings, "min_island_faces", slider=True)

        sub.separator(factor=0.4)
        ops_row = sub.row(align=True)
        ops_row.operator(AUTOUV_OT_merge_islands.bl_idname, text="Merge Islands", icon="AUTOMERGE_ON")
        ops_row.operator(AUTOUV_OT_split_selected.bl_idname, text="Split Selected", icon="UNLINKED")
        ops_row.prop(settings, "picker_split_count", text="")
        sub.prop(settings, "split_balance", slider=True)
        sub.prop(settings, "split_ratio", slider=True)
        sub.prop(settings, "split_direction")
        if space_tag == "v3d":
            sub.operator(island_picker.AUTOUV_OT_two_point_cut.bl_idname, text="2-Point Loop Cut", icon="EDGESEL")

    # 7. Seams Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_seams", default_closed=False)
    hdr.label(text="Seams", icon="EDGESEL")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        bias_row = sub.row(align=True)
        bias_row.prop(settings, "seam_bias", expand=True)

        sub.prop(settings, "join_islands", slider=True)
        sub.separator(factor=0.4)
        sub.prop(settings, "respect_seams")
        sub.prop(settings, "mark_output_seams")
        sub.prop(settings, "symmetry_x")
        sub.prop(settings, "fast_mode")
        sub.prop(settings, "selected_only")

        sub.separator(factor=0.4)
        ops_row = sub.row(align=True)
        ops_row.operator(AUTOUV_OT_redo_selected_island.bl_idname, text="Redo Island", icon="FILE_REFRESH")
        ops_row.operator(AUTOUV_OT_clear_seams.bl_idname, text="Clear Seams", icon="X")

    # 7b. Seam Guidance (Pre-Unwrap Paint) Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_seam_guidance", default_closed=True)
    hdr.label(text="Seam Guidance (Pre-Unwrap)", icon="BRUSH_DATA")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        if space_tag == "v3d":
            paint_on = seam_paint.is_seam_paint_active()
            paint_row = sub.row(align=True)
            paint_row.scale_y = 1.25
            paint_row.operator(
                seam_paint.AUTOUV_OT_seam_paint.bl_idname,
                text="Exit Seam Paint (Esc)" if paint_on else "Enter Seam Paint",
                icon="BRUSH_DATA",
                depress=paint_on,
            )

        b_row = sub.row(align=True)
        b_row.prop(settings, "seam_paint_brush", expand=True)
        sub.prop(settings, "seam_paint_radius", slider=True)
        sub.prop(settings, "seam_paint_strength", slider=True)
        sub.operator(seam_paint.AUTOUV_OT_clear_seam_paint.bl_idname, text="Clear Seam Paint", icon="TRASH")

    # 8. Straighten Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_straighten", default_closed=True)
    hdr.label(text="Straighten", icon="MOD_SIMPLIFY")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        sub.prop(settings, "straighten_strips")
        if settings.straighten_strips:
            sub.prop(settings, "axis_align_rects")
            sub.prop(settings, "straighten_tolerance", slider=True)
        sub.prop(settings, "orient_uvs")

    # 9. Packing & UDIMs Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_packing", default_closed=True)
    hdr.label(text="Packing & UDIMs", icon="PACKAGE")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        sub.prop(settings, "resolution")
        sub.prop(settings, "margin_px")
        sub.prop(settings, "stack_repeats")

        sub.separator(factor=0.4)
        pack_row = sub.row(align=True)
        pack_row.prop(settings, "packing_mode", expand=True)
        sub.prop(settings, "udim_tiles", slider=True)

        if settings.udim_tiles > 1 or settings.udim_mode != "FILL_TILES" or settings.packing_mode == "UDIM":
            strat_row = sub.row(align=True)
            strat_row.prop(settings, "udim_mode", expand=True)
            sub.operator(AUTOUV_OT_sync_udim_grid.bl_idname, text="Sync UDIM Grid", icon="GRID")

        sub.separator(factor=0.4)
        sub.operator(AUTOUV_OT_repack.bl_idname, text="Repack Existing UVs", icon="PACKAGE")

    # 10. Inspect Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_inspect", default_closed=True)
    hdr.label(text="Inspect", icon="SHADING_TEXTURE")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        checker_on = checker.is_checker_active(context)
        sub.operator(
            checker.AUTOUV_OT_toggle_checker.bl_idname,
            text="Remove UV Checker" if checker_on else "Toggle UV Checker",
            icon="CHECKBOX_HLT" if checker_on else "UV_SYNC_SELECT",
            depress=checker_on,
        )
        dist_on = overlays.is_distortion_active(context)
        sub.operator(
            overlays.AUTOUV_OT_toggle_distortion.bl_idname,
            text="Hide Distortion" if dist_on else "Show Distortion",
            icon="SHADING_RENDERED" if dist_on else "COLOR",
            depress=dist_on,
        )
        sub.operator(AUTOUV_OT_select_flipped.bl_idname, text="Select Flipped", icon="NORMALS_FACE")

    # 11. Advanced Solver Controls Section
    hdr, body = layout.panel(f"AUTOUV_PT_{space_tag}_advanced", default_closed=True)
    hdr.label(text="Advanced", icon="PREFERENCES")
    if body is not None:
        card = body.box()
        sub = card.column(align=True)
        sub.use_property_split = True
        sub.use_property_decorate = False

        sub.prop(settings, "organic_mode")
        sub.prop(settings, "use_quad_loops")
        sub.separator(factor=0.4)
        sub.prop(settings, "hard_crease_deg", slider=True)
        sub.prop(settings, "bevel_cap_deg", slider=True)
        sub.prop(settings, "visibility_weight", slider=True)
        sub.prop(settings, "quad_loop_turn_penalty", slider=True)
        sub.prop(settings, "slim_iters", slider=True)
        sub.separator(factor=0.4)
        sub.prop(settings, "coaxial_tube_merge")
        sub.prop(settings, "max_merge_stretch", slider=True)


class VIEW3D_PT_autouv(bpy.types.Panel):
    bl_label = "AutoUV"
    bl_idname = "VIEW3D_PT_autouv"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AutoUV"

    def draw(self, context: bpy.types.Context) -> None:
        _draw_autouv_ui(self.layout, context, "v3d")


class IMAGE_PT_autouv(bpy.types.Panel):
    bl_label = "AutoUV"
    bl_idname = "IMAGE_PT_autouv"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "AutoUV"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.space_data is not None

    def draw(self, context: bpy.types.Context) -> None:
        _draw_autouv_ui(self.layout, context, "img")


def _draw_uv_menu(self, context: bpy.types.Context) -> None:
    layout = self.layout
    layout.separator()
    op = layout.operator(AUTOUV_OT_unwrap.bl_idname, text="AutoUV Unwrap", icon="UV")
    settings = getattr(context.scene, "autouv_settings", None)
    if settings is not None:
        sync_operator_from_settings(op, settings)


_CLASSES = (
    VIEW3D_PT_autouv,
    IMAGE_PT_autouv,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_uv_map.append(_draw_uv_menu)
    if hasattr(bpy.types, "IMAGE_MT_uvs"):
        bpy.types.IMAGE_MT_uvs.append(_draw_uv_menu)


def unregister() -> None:
    if hasattr(bpy.types, "IMAGE_MT_uvs"):
        try:
            bpy.types.IMAGE_MT_uvs.remove(_draw_uv_menu)
        except Exception:
            pass
    try:
        bpy.types.VIEW3D_MT_uv_map.remove(_draw_uv_menu)
    except Exception:
        pass
    for cls in reversed(_CLASSES):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
