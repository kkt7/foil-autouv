from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Optional

import bpy


RESOLUTION_ITEMS = [
    ("512", "512", "512 px atlas resolution"),
    ("1024", "1024", "1024 px atlas resolution"),
    ("2048", "2048", "2048 px atlas resolution"),
    ("4096", "4096", "4096 px atlas resolution"),
    ("8192", "8192", "8192 px (8K) atlas resolution"),
]

ENGINE_MODE_ITEMS = [
    ("ORGANIC", "Organic", "Anatomical quad-loop segmentation with X-symmetry and fewer seams"),
    ("HARD_SURFACE", "Hard Surface", "Bevel-aware quad-loop routing with strip straightening and axis-aligned packing"),
    ("CLASSIC", "Classic", "Legacy Hard-Surface / Normal Foil unwrapper without quad-loop routing"),
]

PICKER_UNWRAP_MODE_ITEMS = [
    ("ORGANIC", "Organic", "Re-unwrap picked islands using Organic loop mode"),
    ("HARD_SURFACE", "Hard Surface", "Re-unwrap picked islands using Hard Surface Smart UV mode"),
]

PICKER_SELECT_MODE_ITEMS = [
    ("CLICK", "Click", "Click to select an island (Shift toggles, Click empty deselects)"),
    ("BOX", "Box (B)", "Drag a box to select UV islands (Shift adds, Ctrl/MMB subtracts)"),
    ("CIRCLE", "Circle (C)", "Brush-select UV islands inside a circle (MMB/Shift subtracts, Wheel resizes)"),
    ("LASSO", "Lasso (Ctrl+RMB)", "Drag a freehand lasso to select UV islands"),
]

SPLIT_DIRECTION_ITEMS = [
    ("AUTO_LONGEST", "Auto Longest", "Cut along clean quad loops perpendicular to the island's longest extent"),
    ("HORIZONTAL", "Horizontal", "Cut horizontally across the UV island (separating V)"),
    ("VERTICAL", "Vertical", "Cut vertically across the UV island (separating U)"),
    ("DISTORTION", "Distortion", "Cut across the highest stretch region"),
]

SEAM_PAINT_BRUSH_ITEMS = [
    ("PROTECT", "Protect (Red)", "Protect area against seam cuts (100x seam cost)"),
    ("ATTRACT", "Attract (Green)", "Attract seam cuts into this area (0.15x seam cost)"),
    ("ERASE", "Erase", "Reset painted seam guidance back to neutral"),
]

UV_TRANSFORM_TOOL_ITEMS = [
    ("TRANSLATE", "Move", "Show 3D UV Move gizmo handles"),
    ("ROTATE", "Rotate", "Show 3D UV Rotate gizmo ring"),
    ("SCALE", "Scale", "Show 3D UV Scale gizmo handles"),
]

UV_BRUSH_ITEMS = [
    ("GRAB", "Grab", "Grab and slide UVs smoothly across the 3D surface tangent plane"),
    ("RELAX", "Relax", "Smoothly relax UV stretching toward neighboring loops"),
    ("PINCH", "Pinch", "Pinch texture inward toward cursor (hold Ctrl to expand)"),
    ("EXPAND", "Expand", "Expand texture outward from cursor (hold Ctrl to pinch)"),
]

PROP_FALLOFF_ITEMS = [
    ("SMOOTH", "Smooth", "Smooth bell-shaped falloff"),
    ("SPHERE", "Sphere", "Spherical falloff"),
    ("LINEAR", "Linear", "Linear falloff"),
    ("SHARP", "Sharp", "Sharp quadratic cusp falloff"),
]

BUILTIN_PRESET_ITEMS = [
    ("HARD_SURFACE", "Hard Surface", "2K, 8px gutter, quad-loop hard-surface routing & strip straightening"),
    ("ORGANIC", "Organic", "2K, 6px gutter, anatomical quad-loop mode with X-symmetry"),
    ("CLASSIC", "Classic", "2K, 8px gutter, legacy Foil unwrap without quad-loop routing"),
    ("GAME_FAST", "Game Asset (Fast)", "2K, 8px gutter, fast visibility & packing with strip straightening"),
    ("VFX_UDIM", "VFX UDIM", "4K, 16px gutter, 4-tile Balanced UDIM packing"),
]

SEAM_BIAS_ITEMS = [
    ("LESS_STRETCH", "Less Stretch", "Allow more seams to keep triangle stretch ultra-low"),
    ("BALANCED", "Balanced", "Balance seam count and UV distortion"),
    ("FEWER_SEAMS", "Fewer Seams", "Merge adjacent regions harder to minimize seam count"),
]

PACKING_MODE_ITEMS = [
    ("SINGLE_TILE", "Single Tile", "Pack all islands into [0, 1] UV space (UDIM 1001)"),
    ("UDIM", "UDIMs", "Pack islands across multiple UDIM tiles (1001, 1002, ...)"),
]

UDIM_MODE_ITEMS = [
    ("FILL_TILES", "Balanced", "Distribute and scale islands uniformly across UDIM tiles"),
    ("BY_OBJECT", "Object", "Assign each selected mesh object to its own UDIM tile"),
    ("BY_MATERIAL", "By Material", "Assign each material slot to its own UDIM tile"),
]

_syncing_preset: bool = False
_PRESET_ENUM_CACHE: list[tuple[str, str, str]] = []
_PRESETS_PATH_OVERRIDE: Optional[Path] = None

_PRESET_KEYS = (
    "engine_mode",
    "resolution",
    "margin_px",
    "fast_mode",
    "respect_seams",
    "mark_output_seams",
    "selected_only",
    "min_island_faces",
    "target_islands",
    "join_islands",
    "seam_bias",
    "orient_uvs",
    "organic_mode",
    "use_quad_loops",
    "symmetry_x",
    "straighten_strips",
    "axis_align_rects",
    "straighten_tolerance",
    "stack_repeats",
    "hard_crease_deg",
    "bevel_cap_deg",
    "visibility_weight",
    "quad_loop_turn_penalty",
    "slim_iters",
    "coaxial_tube_merge",
    "max_merge_stretch",
    "split_balance",
    "split_ratio",
    "split_direction",
    "enable_hard_surface_segmentation",
    "packing_mode",
    "udim_tiles",
    "udim_mode",
)


def get_presets_file_path() -> Path:
    if _PRESETS_PATH_OVERRIDE is not None:
        return _PRESETS_PATH_OVERRIDE
    try:
        pkg = __package__ or "autouv"
        base = Path(bpy.utils.extension_path_user(pkg, create=True))
        return base / "presets.json"
    except Exception:
        return Path(tempfile.gettempdir()) / "autouv_presets.json"


def load_user_presets() -> dict[str, dict]:
    path = get_presets_file_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _write_user_presets(presets: dict[str, dict]) -> None:
    path = get_presets_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(presets, indent=2, sort_keys=True), encoding="utf-8")


def save_user_preset(settings: "AUTOUV_PG_settings", name: str) -> str:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Preset name cannot be empty")
    presets = load_user_presets()
    payload = {}
    for key in _PRESET_KEYS:
        val = getattr(settings, key)
        if isinstance(val, (bool, int, float, str)):
            payload[key] = val
    presets[clean_name] = payload
    _write_user_presets(presets)
    preset_id = f"USER:{clean_name}"
    _sync_apply_id(settings, preset_id)
    return preset_id


def delete_user_preset(settings: "AUTOUV_PG_settings", preset_id: Optional[str] = None) -> bool:
    pid = preset_id if preset_id is not None else str(settings.preset)
    if not pid.startswith("USER:"):
        return False
    name = pid[5:]
    presets = load_user_presets()
    if name not in presets:
        return False
    del presets[name]
    _write_user_presets(presets)
    _sync_apply_id(settings, "HARD_SURFACE")
    return True


def _get_preset_items(_self, _context) -> list[tuple[str, str, str]]:
    global _PRESET_ENUM_CACHE
    items = list(BUILTIN_PRESET_ITEMS)
    user_presets = load_user_presets()
    for uname in sorted(user_presets.keys(), key=lambda s: s.lower()):
        items.append((f"USER:{uname}", uname, f"Saved user preset '{uname}'"))
    items.append(("CUSTOM", "Custom", "Manual configuration (unsaved edits)"))
    _PRESET_ENUM_CACHE = items
    return _PRESET_ENUM_CACHE


def _sync_apply_id(settings: "AUTOUV_PG_settings", preset_id: str) -> None:
    global _syncing_preset
    if _syncing_preset:
        return
    _syncing_preset = True
    try:
        # Refresh dynamic enum cache before setting active ID
        _get_preset_items(settings, None)
        settings.preset = preset_id
        _apply_preset_body(settings, preset_id)
    finally:
        _syncing_preset = False


def _apply_preset_body(settings: "AUTOUV_PG_settings", preset_id: str) -> None:
    if preset_id == "CUSTOM":
        return

    if preset_id.startswith("USER:"):
        name = preset_id[5:]
        payload = load_user_presets().get(name)
        if payload:
            for key in _PRESET_KEYS:
                if key in payload:
                    try:
                        setattr(settings, key, payload[key])
                    except Exception:
                        pass
        return

    # Always keep Respect Existing Seams OFF by default across all built-in presets
    settings.respect_seams = False
    settings.enable_hard_surface_segmentation = True

    if preset_id == "HARD_SURFACE":
        settings.engine_mode = "HARD_SURFACE"
        settings.organic_mode = False
        settings.use_quad_loops = True
        settings.resolution = "2048"
        settings.margin_px = 8
        settings.straighten_strips = True
        settings.axis_align_rects = True
        settings.straighten_tolerance = 3.5
        settings.symmetry_x = False
        settings.fast_mode = False
        settings.seam_bias = "BALANCED"
        settings.join_islands = 0.25
        settings.min_island_faces = 6
        settings.packing_mode = "SINGLE_TILE"
        settings.udim_tiles = 1
        settings.udim_mode = "FILL_TILES"
    elif preset_id == "ORGANIC":
        settings.engine_mode = "ORGANIC"
        settings.organic_mode = True
        settings.use_quad_loops = True
        settings.resolution = "2048"
        settings.margin_px = 6
        settings.straighten_strips = False
        settings.axis_align_rects = True
        settings.straighten_tolerance = 3.0
        settings.symmetry_x = True
        settings.fast_mode = False
        settings.seam_bias = "FEWER_SEAMS"
        settings.join_islands = 0.45
        settings.min_island_faces = 6
        settings.packing_mode = "SINGLE_TILE"
        settings.udim_tiles = 1
        settings.udim_mode = "FILL_TILES"
    elif preset_id == "CLASSIC":
        settings.engine_mode = "CLASSIC"
        settings.organic_mode = False
        settings.use_quad_loops = False
        settings.resolution = "2048"
        settings.margin_px = 8
        settings.straighten_strips = True
        settings.axis_align_rects = True
        settings.straighten_tolerance = 3.5
        settings.symmetry_x = False
        settings.fast_mode = False
        settings.seam_bias = "BALANCED"
        settings.join_islands = 0.30
        settings.min_island_faces = 6
        settings.packing_mode = "SINGLE_TILE"
        settings.udim_tiles = 1
        settings.udim_mode = "FILL_TILES"
    elif preset_id == "GAME_FAST":
        settings.engine_mode = "HARD_SURFACE"
        settings.organic_mode = False
        settings.use_quad_loops = True
        settings.resolution = "2048"
        settings.margin_px = 8
        settings.straighten_strips = True
        settings.axis_align_rects = True
        settings.straighten_tolerance = 4.0
        settings.symmetry_x = False
        settings.fast_mode = True
        settings.seam_bias = "BALANCED"
        settings.join_islands = 0.30
        settings.min_island_faces = 6
        settings.packing_mode = "SINGLE_TILE"
        settings.udim_tiles = 1
        settings.udim_mode = "FILL_TILES"
    elif preset_id == "VFX_UDIM":
        settings.engine_mode = "HARD_SURFACE"
        settings.organic_mode = False
        settings.use_quad_loops = True
        settings.resolution = "4096"
        settings.margin_px = 16
        settings.straighten_strips = True
        settings.axis_align_rects = True
        settings.straighten_tolerance = 3.5
        settings.symmetry_x = False
        settings.fast_mode = False
        settings.seam_bias = "BALANCED"
        settings.join_islands = 0.30
        settings.min_island_faces = 6
        settings.packing_mode = "UDIM"
        settings.udim_tiles = 4
        settings.udim_mode = "FILL_TILES"


def apply_preset_values(settings: "AUTOUV_PG_settings", preset_id: str) -> None:
    if preset_id == "CUSTOM":
        return
    _sync_apply_id(settings, preset_id)


def _mark_preset_custom(settings: "AUTOUV_PG_settings", _context) -> None:
    global _syncing_preset
    if _syncing_preset:
        return
    if settings.preset != "CUSTOM":
        _syncing_preset = True
        try:
            settings.preset = "CUSTOM"
        finally:
            _syncing_preset = False


def _on_hs_param_update(settings: "AUTOUV_PG_settings", context) -> None:
    _mark_preset_custom(settings, context)
    if _syncing_preset or context is None:
        return
    try:
        from . import overlays
        if overlays.is_hs_parts_active(context):
            bpy.ops.uv.autouv_segment_hard_surface()
    except Exception:
        pass


def _on_preset_update(settings: "AUTOUV_PG_settings", _context: bpy.types.Context) -> None:
    global _syncing_preset
    if _syncing_preset:
        return
    pid = str(settings.preset)
    if pid == "CUSTOM":
        return
    _syncing_preset = True
    try:
        _apply_preset_body(settings, pid)
    finally:
        _syncing_preset = False


def _on_engine_mode_update(settings: "AUTOUV_PG_settings", _context: bpy.types.Context) -> None:
    global _syncing_preset
    if _syncing_preset:
        return
    _syncing_preset = True
    try:
        mode = str(settings.engine_mode)
        if mode in {"ORGANIC", "HARD_SURFACE", "CLASSIC"}:
            _get_preset_items(settings, None)
            settings.preset = mode
            _apply_preset_body(settings, mode)
    finally:
        _syncing_preset = False


class AUTOUV_PG_settings(bpy.types.PropertyGroup):
    engine_mode: bpy.props.EnumProperty(
        name="Engine Mode",
        description="Active unwrapping engine pipeline",
        items=ENGINE_MODE_ITEMS,
        default="HARD_SURFACE",
        update=_on_engine_mode_update,
    )
    picker_unwrap_mode: bpy.props.EnumProperty(
        name="Re-Unwrap Mode",
        description="Solver mode used by Unwrap These Again inside the viewport island picker",
        items=PICKER_UNWRAP_MODE_ITEMS,
        default="HARD_SURFACE",
    )
    picker_select_mode: bpy.props.EnumProperty(
        name="Picker Tool",
        description="Selection method in Pick Islands mode",
        items=PICKER_SELECT_MODE_ITEMS,
        default="CLICK",
    )
    picker_split_count: bpy.props.IntProperty(
        name="Split Count",
        description="Target number of pieces when splitting a picked island",
        default=2,
        min=2,
        max=8,
    )
    preset: bpy.props.EnumProperty(
        name="Preset",
        description="One-click parameter preset for common asset workflows",
        items=_get_preset_items,
        update=_on_preset_update,
    )

    # Split controls
    split_balance: bpy.props.FloatProperty(
        name="Quad Balance",
        description="Balance between equal quad counts and pure seam cost when splitting islands",
        default=0.85,
        min=0.0,
        max=1.0,
        precision=2,
        update=_mark_preset_custom,
    )
    split_ratio: bpy.props.FloatProperty(
        name="Split Position",
        description="Target fraction of quads placed into the primary split child (0.50 = equal halves)",
        default=0.50,
        min=0.1,
        max=0.9,
        precision=2,
        update=_mark_preset_custom,
    )
    split_direction: bpy.props.EnumProperty(
        name="Split Direction",
        description="Preferred cut orientation when splitting UV islands",
        items=SPLIT_DIRECTION_ITEMS,
        default="AUTO_LONGEST",
        update=_mark_preset_custom,
    )

    # Parts / Islands control
    enable_hard_surface_segmentation: bpy.props.BoolProperty(
        name="Enable Hard-Surface Segmentation",
        description="Split along sharp creases, normal cones, and beveled caps during Hard-Surface unwrapping",
        default=True,
        update=_mark_preset_custom,
    )
    min_island_faces: bpy.props.IntProperty(
        name="Min Island Quads",
        description="Minimum polygon count for manifold-adjacent UV islands (eliminates tiny confetti)",
        default=6,
        min=0,
        max=32,
        update=_mark_preset_custom,
    )
    target_islands: bpy.props.IntProperty(
        name="Target Islands",
        description="Approximate target UV island count per connected part (0 = Automatic)",
        default=0,
        min=0,
        max=64,
        update=_mark_preset_custom,
    )

    # Seams
    seam_bias: bpy.props.EnumProperty(
        name="Seam Bias",
        description="Trade-off between lower UV distortion and fewer UV seams",
        items=SEAM_BIAS_ITEMS,
        default="BALANCED",
        update=_mark_preset_custom,
    )
    join_islands: bpy.props.FloatProperty(
        name="Join Islands",
        description="Aggressiveness when merging adjacent low-stretch islands",
        default=0.30,
        min=0.0,
        max=1.0,
        precision=2,
        update=_mark_preset_custom,
    )
    fast_mode: bpy.props.BoolProperty(
        name="Fast Mode",
        description="Use faster seam visibility and packing approximations",
        default=False,
        update=_mark_preset_custom,
    )
    respect_seams: bpy.props.BoolProperty(
        name="Respect Existing Seams",
        description="Force Foil to cut along edges already marked as seams",
        default=False,
        update=_mark_preset_custom,
    )
    mark_output_seams: bpy.props.BoolProperty(
        name="Mark Output Seams",
        description="Mark edges where Foil placed UV splits as seams on the mesh",
        default=False,
        update=_mark_preset_custom,
    )
    selected_only: bpy.props.BoolProperty(
        name="Selected Faces Only",
        description="In Edit Mode, unwrap only the selected faces and preserve unselected UVs",
        default=False,
        update=_mark_preset_custom,
    )

    # Pre-Unwrap Seam Guidance Paint
    seam_paint_brush: bpy.props.EnumProperty(
        name="Seam Paint Brush",
        description="Active pre-unwrap seam guidance brush",
        items=SEAM_PAINT_BRUSH_ITEMS,
        default="PROTECT",
    )
    seam_paint_radius: bpy.props.FloatProperty(
        name="Paint Radius",
        description="Seam guidance brush radius in viewport pixels (shortcut: F)",
        default=65.0,
        min=12.0,
        max=300.0,
        precision=1,
    )
    seam_paint_strength: bpy.props.FloatProperty(
        name="Paint Strength",
        description="Seam guidance brush intensity (shortcut: Shift+F)",
        default=0.80,
        min=0.05,
        max=1.0,
        precision=2,
    )

    # Advanced & Straighten
    orient_uvs: bpy.props.BoolProperty(
        name="UV Orientation",
        description="Align each island so 3D world-up (+Z) points along +V in UV space",
        default=False,
        update=_mark_preset_custom,
    )
    organic_mode: bpy.props.BoolProperty(
        name="Organic Loop Mode",
        description="Segment anatomical characters along closed quad edge loops and hidden limb seams",
        default=False,
        update=_mark_preset_custom,
    )
    use_quad_loops: bpy.props.BoolProperty(
        name="Quad-Loop Routing",
        description="Use quad edge-loop seam routing and coaxial tube merging in Hard-Surface mode (off = Classic Legacy)",
        default=True,
        update=_mark_preset_custom,
    )
    symmetry_x: bpy.props.BoolProperty(
        name="X-Symmetry",
        description="Favor seams along the local X=0 mirror plane and symmetrize cut costs",
        default=False,
        update=_mark_preset_custom,
    )
    straighten_strips: bpy.props.BoolProperty(
        name="Straighten Strips",
        description="Rectify quad-dominant strips and grids into orthogonal UV islands",
        default=True,
        update=_mark_preset_custom,
    )
    axis_align_rects: bpy.props.BoolProperty(
        name="Axis-Align Rectangles",
        description="Restrict rectified and rectangular islands to 0/90/180/270-degree packing rotations",
        default=True,
        update=_mark_preset_custom,
    )
    straighten_tolerance: bpy.props.FloatProperty(
        name="Stretch Tolerance",
        description="Maximum Symmetric Dirichlet mean stretch allowed when straightening curved strips",
        default=3.5,
        min=2.0,
        max=10.0,
        step=10,
        precision=2,
        update=_mark_preset_custom,
    )
    stack_repeats: bpy.props.BoolProperty(
        name="Stack Repeats",
        description="Detect congruent duplicate parts and stack them onto shared UV coordinates",
        default=False,
        update=_mark_preset_custom,
    )

    # Advanced Solver Controls
    hard_crease_deg: bpy.props.FloatProperty(
        name="Crease Angle (°)",
        description="Hard-surface dihedral angle threshold above which edges split before disk cutting",
        default=45.0,
        min=15.0,
        max=90.0,
        precision=1,
        update=_on_hs_param_update,
    )
    bevel_cap_deg: bpy.props.FloatProperty(
        name="Bevel Cap Threshold (°)",
        description="Two-ring normal angle change for bevel-aware planar cap separation",
        default=60.0,
        min=20.0,
        max=90.0,
        precision=1,
        update=_on_hs_param_update,
    )
    visibility_weight: bpy.props.FloatProperty(
        name="Visibility Weight",
        description="How strongly seams hide in occluded areas (0 = ignore occlusion, 2 = strong bias)",
        default=1.0,
        min=0.0,
        max=2.0,
        precision=2,
        update=_mark_preset_custom,
    )
    quad_loop_turn_penalty: bpy.props.FloatProperty(
        name="Quad-Loop Turn Penalty",
        description="How strictly seam routing stays locked onto continuous valence-4 quad loops",
        default=4.5,
        min=0.0,
        max=10.0,
        precision=2,
        update=_mark_preset_custom,
    )
    slim_iters: bpy.props.IntProperty(
        name="SLIM Iterations",
        description="Maximum SLIM local-global flattening iterations per island (quality vs. speed)",
        default=24,
        min=5,
        max=100,
        update=_mark_preset_custom,
    )
    coaxial_tube_merge: bpy.props.BoolProperty(
        name="Coaxial Tube Merge",
        description="Merge coaxial sleeve rings along limbs/tubes when within stretch bounds",
        default=True,
        update=_mark_preset_custom,
    )
    max_merge_stretch: bpy.props.FloatProperty(
        name="Max Merge Stretch",
        description="Maximum Symmetric Dirichlet mean stretch ceiling when merging islands or tubes",
        default=3.8,
        min=1.5,
        max=12.0,
        precision=2,
        update=_mark_preset_custom,
    )

    # 3D Viewport UV Edit & Sculpt
    uv_transform_tool: bpy.props.EnumProperty(
        name="Transform Gizmo",
        description="Active 3D viewport UV transform gizmo",
        items=UV_TRANSFORM_TOOL_ITEMS,
        default="TRANSLATE",
    )
    uv_brush_type: bpy.props.EnumProperty(
        name="Brush",
        description="Active 3D viewport UV sculpt brush",
        items=UV_BRUSH_ITEMS,
        default="GRAB",
    )
    uv_brush_radius: bpy.props.FloatProperty(
        name="Radius",
        description="Brush radius in viewport pixels (shortcut: F)",
        default=75.0,
        min=15.0,
        max=300.0,
        precision=1,
    )
    uv_brush_strength: bpy.props.FloatProperty(
        name="Strength",
        description="Brush stroke intensity (shortcut: Shift+F)",
        default=0.50,
        min=0.01,
        max=1.0,
        precision=2,
    )
    uv_brush_pin_borders: bpy.props.BoolProperty(
        name="Pin Island Borders",
        description="Keep UV island outer boundary vertices pinned during sculpt strokes",
        default=True,
    )
    uv_prop_enabled: bpy.props.BoolProperty(
        name="Proportional Editing",
        description="Smoothly deform neighboring UVs along the same island during 3D UV transforms",
        default=True,
    )
    uv_prop_size: bpy.props.FloatProperty(
        name="Proportional Size",
        description="3D world-space falloff radius for proportional 3D UV transforms",
        default=0.35,
        min=0.01,
        max=50.0,
        precision=2,
    )
    uv_prop_falloff: bpy.props.EnumProperty(
        name="Falloff",
        description="Distance falloff curve for proportional 3D UV transforms",
        items=PROP_FALLOFF_ITEMS,
        default="SMOOTH",
    )

    # Packing & UDIMs
    resolution: bpy.props.EnumProperty(
        name="Resolution",
        description="Target texture resolution used to scale island margins",
        items=RESOLUTION_ITEMS,
        default="1024",
        update=_mark_preset_custom,
    )
    margin_px: bpy.props.IntProperty(
        name="Margin (px)",
        description="Minimum gutter between UV islands in pixels at the chosen resolution",
        default=4,
        min=0,
        max=64,
        update=_mark_preset_custom,
    )
    packing_mode: bpy.props.EnumProperty(
        name="Packing Mode",
        description="Pack into a single tile or across multiple UDIM tiles",
        items=PACKING_MODE_ITEMS,
        default="SINGLE_TILE",
        update=_mark_preset_custom,
    )
    udim_tiles: bpy.props.IntProperty(
        name="UDIM Tiles",
        description="Number of consecutive UDIM tiles (1 = Single Tile, 2..20 = Multi-Tile UDIMs)",
        default=1,
        min=1,
        max=20,
        update=_mark_preset_custom,
    )
    udim_mode: bpy.props.EnumProperty(
        name="UDIM Strategy",
        description="How islands are distributed across UDIM tiles",
        items=UDIM_MODE_ITEMS,
        default="FILL_TILES",
        update=_mark_preset_custom,
    )

    # Live last-run stats & distortion telemetry
    has_stats: bpy.props.BoolProperty(default=False)
    last_islands: bpy.props.IntProperty(default=0)
    last_coverage_pct: bpy.props.FloatProperty(default=0.0)
    last_udims_used: bpy.props.IntProperty(default=1)
    last_runtime_ms: bpy.props.FloatProperty(default=0.0)
    last_pct_over_1_5x: bpy.props.FloatProperty(default=0.0)
    last_max_stretch: bpy.props.FloatProperty(default=1.0)


def sync_operator_from_settings(op, settings: AUTOUV_PG_settings) -> None:
    op.resolution = settings.resolution
    op.margin_px = settings.margin_px
    op.fast_mode = settings.fast_mode
    op.respect_seams = settings.respect_seams
    op.mark_output_seams = settings.mark_output_seams
    op.straighten_strips = settings.straighten_strips
    op.axis_align_rects = settings.axis_align_rects
    op.straighten_tolerance = settings.straighten_tolerance
    op.symmetry_x = settings.symmetry_x
    op.selected_only = settings.selected_only
    op.min_island_faces = settings.min_island_faces
    op.target_islands = settings.target_islands
    op.join_islands = settings.join_islands
    op.seam_bias = settings.seam_bias
    op.orient_uvs = settings.orient_uvs
    op.organic_mode = settings.organic_mode
    op.use_quad_loops = settings.use_quad_loops
    op.stack_repeats = settings.stack_repeats
    op.hard_crease_deg = settings.hard_crease_deg
    op.bevel_cap_deg = settings.bevel_cap_deg
    op.visibility_weight = settings.visibility_weight
    op.quad_loop_turn_penalty = settings.quad_loop_turn_penalty
    op.slim_iters = settings.slim_iters
    op.coaxial_tube_merge = settings.coaxial_tube_merge
    op.max_merge_stretch = settings.max_merge_stretch
    op.enable_hard_surface_segmentation = settings.enable_hard_surface_segmentation
    use_udim = settings.udim_tiles > 1 or settings.udim_mode != "FILL_TILES" or settings.packing_mode == "UDIM"
    op.packing_mode = "UDIM" if use_udim else "SINGLE_TILE"
    op.udim_tiles = max(1, settings.udim_tiles)
    op.udim_mode = settings.udim_mode


def register() -> None:
    bpy.utils.register_class(AUTOUV_PG_settings)
    bpy.types.Scene.autouv_settings = bpy.props.PointerProperty(type=AUTOUV_PG_settings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "autouv_settings"):
        del bpy.types.Scene.autouv_settings
    if getattr(AUTOUV_PG_settings, "is_registered", False):
        bpy.utils.unregister_class(AUTOUV_PG_settings)
