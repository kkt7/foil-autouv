from __future__ import annotations

import atexit
import ctypes
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np


FOIL_STATUS_OK = 0
FOIL_STATUS_INVALID_INPUT = 1
FOIL_STATUS_UNWRAP_ERROR = 2
FOIL_STATUS_PANIC = 3

SEAM_BIAS_MAP = {
    "LESS_STRETCH": 0,
    "BALANCED": 1,
    "FEWER_SEAMS": 2,
}

SPLIT_DIRECTION_MAP = {
    "AUTO_LONGEST": 0,
    "HORIZONTAL": 1,
    "VERTICAL": 2,
    "DISTORTION": 3,
}


class FoilResult(ctypes.Structure):
    _fields_ = [
        ("uvs_ptr", ctypes.POINTER(ctypes.c_float)),
        ("uvs_len", ctypes.c_size_t),
        ("status", ctypes.c_int32),
        ("chart_count", ctypes.c_uint32),
        ("udim_tiles_used", ctypes.c_uint32),
        ("pack_coverage", ctypes.c_float),
        ("runtime_ms", ctypes.c_float),
        ("pct_over_1_5x", ctypes.c_float),
        ("max_stretch", ctypes.c_float),
    ]


class FoilSeamResult(ctypes.Structure):
    _fields_ = [
        ("edges_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("edges_len", ctypes.c_size_t),
        ("status", ctypes.c_int32),
    ]


class FoilPartResult(ctypes.Structure):
    _fields_ = [
        ("parts_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("parts_len", ctypes.c_size_t),
        ("part_count", ctypes.c_uint32),
        ("status", ctypes.c_int32),
    ]


class FoilUnwrapConfig(ctypes.Structure):
    _fields_ = [
        ("margin_px", ctypes.c_uint32),
        ("resolution", ctypes.c_uint32),
        ("fast", ctypes.c_bool),
        ("straighten_strips", ctypes.c_bool),
        ("axis_align_rects", ctypes.c_bool),
        ("straighten_tolerance", ctypes.c_float),
        ("symmetry_x", ctypes.c_bool),
        ("udim_tiles", ctypes.c_uint32),
        ("min_island_faces", ctypes.c_uint32),
        ("target_islands", ctypes.c_uint32),
        ("join_islands", ctypes.c_float),
        ("seam_bias", ctypes.c_uint8),
        ("orient_uvs", ctypes.c_bool),
        ("stack_repeats", ctypes.c_bool),
        ("organic_mode", ctypes.c_bool),
        ("use_quad_loops", ctypes.c_bool),
        ("hard_crease_deg", ctypes.c_float),
        ("bevel_cap_deg", ctypes.c_float),
        ("visibility_weight", ctypes.c_float),
        ("quad_loop_turn_penalty", ctypes.c_float),
        ("slim_iters", ctypes.c_uint32),
        ("coaxial_tube_merge", ctypes.c_bool),
        ("max_merge_stretch", ctypes.c_float),
        ("force_split_to_target", ctypes.c_bool),
        ("split_balance", ctypes.c_float),
        ("split_ratio", ctypes.c_float),
        ("split_direction", ctypes.c_uint8),
        ("enable_hard_surface_segmentation", ctypes.c_bool),
        ("edge_weight_pairs_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("edge_weight_values_ptr", ctypes.POINTER(ctypes.c_float)),
        ("edge_weight_count", ctypes.c_size_t),
    ]


_LIB: Optional[ctypes.CDLL] = None
_TEMP_DLL_PATHS: list[Path] = []


def _cleanup_temp_dlls() -> None:
    for path in _TEMP_DLL_PATHS:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_cleanup_temp_dlls)


def _library_filename() -> str:
    if sys.platform == "win32":
        return "foil_ffi.dll"
    if sys.platform == "darwin":
        return "libfoil_ffi.dylib"
    return "libfoil_ffi.so"


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.foil_unwrap.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_uint32),  # forced_seams_ptr
        ctypes.c_size_t,                  # forced_seam_count
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.c_uint32,                  # margin_px
        ctypes.c_uint32,                  # resolution
        ctypes.c_bool,                    # fast
        ctypes.c_bool,                    # straighten_strips
        ctypes.c_bool,                    # axis_align_rects
        ctypes.c_float,                   # straighten_tolerance
        ctypes.c_bool,                    # symmetry_x
        ctypes.c_uint32,                  # udim_tiles
        ctypes.c_uint32,                  # min_island_faces
        ctypes.c_uint32,                  # target_islands
        ctypes.c_float,                   # join_islands
        ctypes.c_uint8,                   # seam_bias
        ctypes.c_bool,                    # orient_uvs
        ctypes.c_bool,                    # stack_repeats
        ctypes.c_bool,                    # organic_mode
        ctypes.c_bool,                    # use_quad_loops
    ]
    lib.foil_unwrap.restype = FoilResult

    lib.foil_unwrap_with_config.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_uint32),  # forced_seams_ptr
        ctypes.c_size_t,                  # forced_seam_count
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.POINTER(FoilUnwrapConfig), # config_ptr
    ]
    lib.foil_unwrap_with_config.restype = FoilResult

    lib.foil_free_result.argtypes = [FoilResult]
    lib.foil_free_result.restype = None

    lib.foil_preview_seams.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_uint32),  # forced_seams_ptr
        ctypes.c_size_t,                  # forced_seam_count
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.c_bool,                    # fast
        ctypes.c_bool,                    # symmetry_x
        ctypes.c_bool,                    # organic_mode
        ctypes.c_bool,                    # use_quad_loops
    ]
    lib.foil_preview_seams.restype = FoilSeamResult

    lib.foil_preview_seams_with_config.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_uint32),  # forced_seams_ptr
        ctypes.c_size_t,                  # forced_seam_count
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.POINTER(FoilUnwrapConfig), # config_ptr
    ]
    lib.foil_preview_seams_with_config.restype = FoilSeamResult

    lib.foil_free_seams.argtypes = [FoilSeamResult]
    lib.foil_free_seams.restype = None

    lib.foil_segment_parts_with_config.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_uint32),  # forced_seams_ptr
        ctypes.c_size_t,                  # forced_seam_count
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.POINTER(FoilUnwrapConfig), # config_ptr
    ]
    lib.foil_segment_parts_with_config.restype = FoilPartResult

    lib.foil_free_parts.argtypes = [FoilPartResult]
    lib.foil_free_parts.restype = None

    lib.foil_pack_existing.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # positions_ptr
        ctypes.c_size_t,                  # vertex_count
        ctypes.POINTER(ctypes.c_uint32),  # faces_ptr
        ctypes.c_size_t,                  # face_count
        ctypes.POINTER(ctypes.c_float),   # uvs_ptr
        ctypes.POINTER(ctypes.c_uint32),  # face_groups_ptr
        ctypes.c_size_t,                  # face_group_count
        ctypes.c_uint32,                  # margin_px
        ctypes.c_uint32,                  # resolution
        ctypes.c_bool,                    # fast
        ctypes.c_bool,                    # axis_align_rects
        ctypes.c_bool,                    # orient_uvs
        ctypes.c_bool,                    # stack_repeats
        ctypes.c_uint32,                  # udim_tiles
    ]
    lib.foil_pack_existing.restype = FoilResult


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = Path(__file__).resolve().parent / "bin" / _library_filename()
    if not lib_path.is_file():
        raise FileNotFoundError(f"Foil native library not found at: {lib_path}")

    if sys.platform == "win32":
        # Copy to a temp DLL so cargo/build scripts can overwrite bin/foil_ffi.dll while Blender stays open.
        with tempfile.NamedTemporaryFile(prefix="foil_ffi_", suffix=".dll", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        shutil.copy2(lib_path, tmp_path)
        _TEMP_DLL_PATHS.append(tmp_path)
        load_target = tmp_path
    else:
        load_target = lib_path

    lib = ctypes.CDLL(str(load_target))
    _configure_signatures(lib)
    _LIB = lib
    return lib


def _prepare_mesh_buffers(positions, faces, forced_seams=None, face_groups=None):
    pos_arr = np.ascontiguousarray(positions, dtype=np.float32)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or pos_arr.shape[0] == 0:
        raise ValueError(f"positions must have shape (V, 3) with V > 0, got {pos_arr.shape}")

    face_arr = np.ascontiguousarray(faces, dtype=np.uint32)
    if face_arr.ndim != 2 or face_arr.shape[1] != 3 or face_arr.shape[0] == 0:
        raise ValueError(f"faces must have shape (F, 3) with F > 0, got {face_arr.shape}")

    vertex_count = int(pos_arr.shape[0])
    face_count = int(face_arr.shape[0])

    if forced_seams is not None and len(forced_seams) > 0:
        seams_arr = np.ascontiguousarray(forced_seams, dtype=np.uint32)
        if seams_arr.ndim != 2 or seams_arr.shape[1] != 2:
            raise ValueError(f"forced_seams must have shape (S, 2), got {seams_arr.shape}")
        seams_ptr = seams_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        seam_count = int(seams_arr.shape[0])
    else:
        seams_arr = None
        seams_ptr = None
        seam_count = 0

    if face_groups is not None and len(face_groups) > 0:
        groups_arr = np.ascontiguousarray(face_groups, dtype=np.uint32).ravel()
        if groups_arr.shape[0] != face_count:
            raise ValueError(
                f"face_groups length ({groups_arr.shape[0]}) must match face_count ({face_count})"
            )
        groups_ptr = groups_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        group_count = int(groups_arr.shape[0])
    else:
        groups_arr = None
        groups_ptr = None
        group_count = 0

    return (
        pos_arr,
        face_arr,
        vertex_count,
        face_count,
        seams_arr,
        seams_ptr,
        seam_count,
        groups_arr,
        groups_ptr,
        group_count,
    )


def _check_status_and_extract_uvs(result: FoilResult, face_count: int) -> tuple[np.ndarray, dict]:
    if result.status == FOIL_STATUS_INVALID_INPUT:
        raise RuntimeError("Foil rejected mesh input as invalid")
    if result.status == FOIL_STATUS_UNWRAP_ERROR:
        raise RuntimeError("Foil failed while unwrapping and packing the mesh")
    if result.status == FOIL_STATUS_PANIC:
        raise RuntimeError("Foil encountered an unexpected internal panic")
    if result.status != FOIL_STATUS_OK:
        raise RuntimeError(f"Foil returned unknown status code {result.status}")

    expected_len = face_count * 6
    if not result.uvs_ptr or result.uvs_len != expected_len:
        raise RuntimeError(
            f"Foil returned unexpected UV buffer length {result.uvs_len} (expected {expected_len})"
        )

    uvs = np.ctypeslib.as_array(result.uvs_ptr, shape=(face_count, 3, 2)).copy()
    stats = {
        "chart_count": int(result.chart_count),
        "udim_tiles_used": int(result.udim_tiles_used),
        "pack_coverage": float(result.pack_coverage),
        "runtime_ms": float(result.runtime_ms),
        "pct_over_1_5x": float(result.pct_over_1_5x),
        "max_stretch": float(result.max_stretch),
    }
    return uvs, stats


def _seam_bias_to_u8(seam_bias: int | str) -> int:
    if isinstance(seam_bias, str):
        return SEAM_BIAS_MAP.get(seam_bias.upper(), 1)
    return max(0, min(2, int(seam_bias)))


def _split_direction_to_u8(split_direction: int | str) -> int:
    if isinstance(split_direction, str):
        return SPLIT_DIRECTION_MAP.get(split_direction.upper(), 0)
    return max(0, min(3, int(split_direction)))


def _prepare_edge_weights(edge_weight_pairs=None, edge_weight_values=None):
    if edge_weight_pairs is None or edge_weight_values is None or len(edge_weight_pairs) == 0:
        return None, None, None, None, 0
    pairs_arr = np.ascontiguousarray(edge_weight_pairs, dtype=np.uint32)
    vals_arr = np.ascontiguousarray(edge_weight_values, dtype=np.float32).ravel()
    if pairs_arr.ndim != 2 or pairs_arr.shape[1] != 2 or pairs_arr.shape[0] != vals_arr.shape[0]:
        raise ValueError(
            f"edge_weight_pairs {pairs_arr.shape} and edge_weight_values {vals_arr.shape} shape mismatch"
        )
    return (
        pairs_arr,
        vals_arr,
        pairs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        vals_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(pairs_arr.shape[0]),
    )


def _build_ffi_config(
    margin_px: int = 4,
    resolution: int = 1024,
    fast: bool = False,
    straighten_strips: bool = True,
    axis_align_rects: bool = True,
    straighten_tolerance: float = 3.5,
    symmetry_x: bool = False,
    udim_tiles: int = 1,
    min_island_faces: int = 6,
    target_islands: int = 0,
    join_islands: float = 0.30,
    seam_bias: int | str = "BALANCED",
    orient_uvs: bool = False,
    stack_repeats: bool = False,
    organic_mode: bool = False,
    use_quad_loops: bool = True,
    hard_crease_deg: float = 45.0,
    bevel_cap_deg: float = 60.0,
    visibility_weight: float = 1.0,
    quad_loop_turn_penalty: float = 4.5,
    slim_iters: int = 24,
    coaxial_tube_merge: bool = True,
    max_merge_stretch: float = 3.8,
    force_split_to_target: bool = False,
    split_balance: float = 0.85,
    split_ratio: float = 0.50,
    split_direction: int | str = "AUTO_LONGEST",
    enable_hard_surface_segmentation: bool = True,
    edge_weight_pairs=None,
    edge_weight_values=None,
) -> tuple[FoilUnwrapConfig, tuple]:
    wp_arr, wv_arr, wp_ptr, wv_ptr, w_cnt = _prepare_edge_weights(edge_weight_pairs, edge_weight_values)
    cfg = FoilUnwrapConfig(
        margin_px=max(0, int(margin_px)),
        resolution=max(64, int(resolution)),
        fast=bool(fast),
        straighten_strips=bool(straighten_strips),
        axis_align_rects=bool(axis_align_rects),
        straighten_tolerance=float(straighten_tolerance),
        symmetry_x=bool(symmetry_x),
        udim_tiles=max(1, int(udim_tiles)),
        min_island_faces=max(0, int(min_island_faces)),
        target_islands=max(0, int(target_islands)),
        join_islands=max(0.0, min(1.0, float(join_islands))),
        seam_bias=_seam_bias_to_u8(seam_bias),
        orient_uvs=bool(orient_uvs),
        stack_repeats=bool(stack_repeats),
        organic_mode=bool(organic_mode),
        use_quad_loops=bool(use_quad_loops),
        hard_crease_deg=float(hard_crease_deg),
        bevel_cap_deg=float(bevel_cap_deg),
        visibility_weight=float(visibility_weight),
        quad_loop_turn_penalty=float(quad_loop_turn_penalty),
        slim_iters=max(1, int(slim_iters)),
        coaxial_tube_merge=bool(coaxial_tube_merge),
        max_merge_stretch=float(max_merge_stretch),
        force_split_to_target=bool(force_split_to_target),
        split_balance=max(0.0, min(1.0, float(split_balance))),
        split_ratio=max(0.1, min(0.9, float(split_ratio))),
        split_direction=_split_direction_to_u8(split_direction),
        enable_hard_surface_segmentation=bool(enable_hard_surface_segmentation),
        edge_weight_pairs_ptr=wp_ptr,
        edge_weight_values_ptr=wv_ptr,
        edge_weight_count=w_cnt,
    )
    return cfg, (wp_arr, wv_arr)


def unwrap_with_stats(
    positions,
    faces,
    forced_seams=None,
    face_groups=None,
    margin_px: int = 4,
    resolution: int = 1024,
    fast: bool = False,
    straighten_strips: bool = True,
    axis_align_rects: bool = True,
    straighten_tolerance: float = 3.5,
    symmetry_x: bool = False,
    udim_tiles: int = 1,
    min_island_faces: int = 6,
    target_islands: int = 0,
    join_islands: float = 0.30,
    seam_bias: int | str = "BALANCED",
    orient_uvs: bool = False,
    stack_repeats: bool = False,
    organic_mode: bool = False,
    use_quad_loops: bool = True,
    hard_crease_deg: float = 45.0,
    bevel_cap_deg: float = 60.0,
    visibility_weight: float = 1.0,
    quad_loop_turn_penalty: float = 4.5,
    slim_iters: int = 24,
    coaxial_tube_merge: bool = True,
    max_merge_stretch: float = 3.8,
    force_split_to_target: bool = False,
    split_balance: float = 0.85,
    split_ratio: float = 0.50,
    split_direction: int | str = "AUTO_LONGEST",
    enable_hard_surface_segmentation: bool = True,
    edge_weight_pairs=None,
    edge_weight_values=None,
) -> tuple[np.ndarray, dict]:
    """Unwrap a triangle mesh and return `(uvs[face_count, 3, 2], stats)`."""
    (
        pos_arr,
        face_arr,
        vertex_count,
        face_count,
        _seams_arr,
        seams_ptr,
        seam_count,
        _groups_arr,
        groups_ptr,
        group_count,
    ) = _prepare_mesh_buffers(positions, faces, forced_seams, face_groups)

    cfg, _keepalive = _build_ffi_config(
        margin_px=margin_px,
        resolution=resolution,
        fast=fast,
        straighten_strips=straighten_strips,
        axis_align_rects=axis_align_rects,
        straighten_tolerance=straighten_tolerance,
        symmetry_x=symmetry_x,
        udim_tiles=udim_tiles,
        min_island_faces=min_island_faces,
        target_islands=target_islands,
        join_islands=join_islands,
        seam_bias=seam_bias,
        orient_uvs=orient_uvs,
        stack_repeats=stack_repeats,
        organic_mode=organic_mode,
        use_quad_loops=use_quad_loops,
        hard_crease_deg=hard_crease_deg,
        bevel_cap_deg=bevel_cap_deg,
        visibility_weight=visibility_weight,
        quad_loop_turn_penalty=quad_loop_turn_penalty,
        slim_iters=slim_iters,
        coaxial_tube_merge=coaxial_tube_merge,
        max_merge_stretch=max_merge_stretch,
        force_split_to_target=force_split_to_target,
        split_balance=split_balance,
        split_ratio=split_ratio,
        split_direction=split_direction,
        enable_hard_surface_segmentation=enable_hard_surface_segmentation,
        edge_weight_pairs=edge_weight_pairs,
        edge_weight_values=edge_weight_values,
    )

    lib = _get_lib()
    result = lib.foil_unwrap_with_config(
        pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vertex_count,
        face_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        face_count,
        seams_ptr,
        seam_count,
        groups_ptr,
        group_count,
        ctypes.byref(cfg),
    )

    try:
        return _check_status_and_extract_uvs(result, face_count)
    finally:
        lib.foil_free_result(result)


def unwrap(
    positions,
    faces,
    forced_seams=None,
    face_groups=None,
    margin_px: int = 4,
    resolution: int = 1024,
    fast: bool = False,
    straighten_strips: bool = True,
    axis_align_rects: bool = True,
    straighten_tolerance: float = 3.5,
    symmetry_x: bool = False,
    udim_tiles: int = 1,
    min_island_faces: int = 6,
    target_islands: int = 0,
    join_islands: float = 0.30,
    seam_bias: int | str = "BALANCED",
    orient_uvs: bool = False,
    stack_repeats: bool = False,
    organic_mode: bool = False,
    use_quad_loops: bool = True,
    hard_crease_deg: float = 45.0,
    bevel_cap_deg: float = 60.0,
    visibility_weight: float = 1.0,
    quad_loop_turn_penalty: float = 4.5,
    slim_iters: int = 24,
    coaxial_tube_merge: bool = True,
    max_merge_stretch: float = 3.8,
    force_split_to_target: bool = False,
    split_balance: float = 0.85,
    split_ratio: float = 0.50,
    split_direction: int | str = "AUTO_LONGEST",
    enable_hard_surface_segmentation: bool = True,
    edge_weight_pairs=None,
    edge_weight_values=None,
) -> np.ndarray:
    """Unwrap a triangle mesh and return an owned float32 array of shape (face_count, 3, 2)."""
    uvs, _ = unwrap_with_stats(
        positions=positions,
        faces=faces,
        forced_seams=forced_seams,
        face_groups=face_groups,
        margin_px=margin_px,
        resolution=resolution,
        fast=fast,
        straighten_strips=straighten_strips,
        axis_align_rects=axis_align_rects,
        straighten_tolerance=straighten_tolerance,
        symmetry_x=symmetry_x,
        udim_tiles=udim_tiles,
        min_island_faces=min_island_faces,
        target_islands=target_islands,
        join_islands=join_islands,
        seam_bias=seam_bias,
        orient_uvs=orient_uvs,
        stack_repeats=stack_repeats,
        organic_mode=organic_mode,
        use_quad_loops=use_quad_loops,
        hard_crease_deg=hard_crease_deg,
        bevel_cap_deg=bevel_cap_deg,
        visibility_weight=visibility_weight,
        quad_loop_turn_penalty=quad_loop_turn_penalty,
        slim_iters=slim_iters,
        coaxial_tube_merge=coaxial_tube_merge,
        max_merge_stretch=max_merge_stretch,
        force_split_to_target=force_split_to_target,
        split_balance=split_balance,
        split_ratio=split_ratio,
        split_direction=split_direction,
        enable_hard_surface_segmentation=enable_hard_surface_segmentation,
        edge_weight_pairs=edge_weight_pairs,
        edge_weight_values=edge_weight_values,
    )
    return uvs


def preview_seams(
    positions,
    faces,
    forced_seams=None,
    face_groups=None,
    fast: bool = False,
    symmetry_x: bool = False,
    organic_mode: bool = False,
    use_quad_loops: bool = True,
    hard_crease_deg: float = 45.0,
    bevel_cap_deg: float = 60.0,
    visibility_weight: float = 1.0,
    quad_loop_turn_penalty: float = 4.5,
    enable_hard_surface_segmentation: bool = True,
    edge_weight_pairs=None,
    edge_weight_values=None,
) -> np.ndarray:
    """Predict UV seam vertex pairs `(S, 2)` via segmentation without flattening or packing."""
    (
        pos_arr,
        face_arr,
        vertex_count,
        face_count,
        _seams_arr,
        seams_ptr,
        seam_count,
        _groups_arr,
        groups_ptr,
        group_count,
    ) = _prepare_mesh_buffers(positions, faces, forced_seams, face_groups)

    cfg, _keepalive = _build_ffi_config(
        fast=fast,
        symmetry_x=symmetry_x,
        organic_mode=organic_mode,
        use_quad_loops=use_quad_loops,
        hard_crease_deg=hard_crease_deg,
        bevel_cap_deg=bevel_cap_deg,
        visibility_weight=visibility_weight,
        quad_loop_turn_penalty=quad_loop_turn_penalty,
        enable_hard_surface_segmentation=enable_hard_surface_segmentation,
        edge_weight_pairs=edge_weight_pairs,
        edge_weight_values=edge_weight_values,
    )

    lib = _get_lib()
    result = lib.foil_preview_seams_with_config(
        pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vertex_count,
        face_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        face_count,
        seams_ptr,
        seam_count,
        groups_ptr,
        group_count,
        ctypes.byref(cfg),
    )

    try:
        if result.status == FOIL_STATUS_INVALID_INPUT:
            raise RuntimeError("Foil rejected mesh input as invalid")
        if result.status == FOIL_STATUS_UNWRAP_ERROR:
            raise RuntimeError("Foil failed while predicting seams")
        if result.status == FOIL_STATUS_PANIC:
            raise RuntimeError("Foil encountered an unexpected internal panic")
        if result.status != FOIL_STATUS_OK:
            raise RuntimeError(f"Foil returned unknown status code {result.status}")

        if not result.edges_ptr or result.edges_len == 0:
            return np.zeros((0, 2), dtype=np.uint32)
        return np.ctypeslib.as_array(
            result.edges_ptr, shape=(result.edges_len // 2, 2)
        ).copy()
    finally:
        lib.foil_free_seams(result)


def segment_hard_surface_parts(
    positions,
    faces,
    forced_seams=None,
    face_groups=None,
    fast: bool = False,
    symmetry_x: bool = False,
    use_quad_loops: bool = True,
    hard_crease_deg: float = 45.0,
    bevel_cap_deg: float = 60.0,
    visibility_weight: float = 1.0,
    quad_loop_turn_penalty: float = 4.5,
    edge_weight_pairs=None,
    edge_weight_values=None,
) -> tuple[np.ndarray, int]:
    """Run hard-surface segmentation only and return `(part_ids_u32[face_count], part_count)`."""
    (
        pos_arr,
        face_arr,
        vertex_count,
        face_count,
        _seams_arr,
        seams_ptr,
        seam_count,
        _groups_arr,
        groups_ptr,
        group_count,
    ) = _prepare_mesh_buffers(positions, faces, forced_seams, face_groups)

    cfg, _keepalive = _build_ffi_config(
        fast=fast,
        symmetry_x=symmetry_x,
        organic_mode=False,
        use_quad_loops=use_quad_loops,
        hard_crease_deg=hard_crease_deg,
        bevel_cap_deg=bevel_cap_deg,
        visibility_weight=visibility_weight,
        quad_loop_turn_penalty=quad_loop_turn_penalty,
        enable_hard_surface_segmentation=True,
        edge_weight_pairs=edge_weight_pairs,
        edge_weight_values=edge_weight_values,
    )

    lib = _get_lib()
    result = lib.foil_segment_parts_with_config(
        pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vertex_count,
        face_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        face_count,
        seams_ptr,
        seam_count,
        groups_ptr,
        group_count,
        ctypes.byref(cfg),
    )

    try:
        if result.status == FOIL_STATUS_INVALID_INPUT:
            raise RuntimeError("Foil rejected mesh input as invalid")
        if result.status == FOIL_STATUS_UNWRAP_ERROR:
            raise RuntimeError("Foil failed during hard-surface part segmentation")
        if result.status == FOIL_STATUS_PANIC:
            raise RuntimeError("Foil encountered an unexpected internal panic")
        if result.status != FOIL_STATUS_OK:
            raise RuntimeError(f"Foil returned unknown status code {result.status}")

        if not result.parts_ptr or result.parts_len == 0:
            return np.zeros((0,), dtype=np.uint32), 0
        arr = np.ctypeslib.as_array(result.parts_ptr, shape=(result.parts_len,)).copy()
        return arr, int(result.part_count)
    finally:
        lib.foil_free_parts(result)


def pack_existing(
    positions,
    faces,
    uvs,
    face_groups=None,
    margin_px: int = 4,
    resolution: int = 1024,
    fast: bool = False,
    axis_align_rects: bool = True,
    orient_uvs: bool = False,
    stack_repeats: bool = False,
    udim_tiles: int = 1,
) -> tuple[np.ndarray, dict]:
    """Repack existing triangle-corner UVs `(face_count, 3, 2)` without re-cutting seams."""
    (
        pos_arr,
        face_arr,
        vertex_count,
        face_count,
        _seams_arr,
        _seams_ptr,
        _seam_count,
        _groups_arr,
        groups_ptr,
        group_count,
    ) = _prepare_mesh_buffers(positions, faces, None, face_groups)

    uvs_arr = np.ascontiguousarray(uvs, dtype=np.float32)
    if uvs_arr.shape != (face_count, 3, 2):
        raise ValueError(f"uvs must have shape ({face_count}, 3, 2), got {uvs_arr.shape}")

    lib = _get_lib()
    result = lib.foil_pack_existing(
        pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vertex_count,
        face_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        face_count,
        uvs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        groups_ptr,
        group_count,
        max(0, int(margin_px)),
        max(64, int(resolution)),
        bool(fast),
        bool(axis_align_rects),
        bool(orient_uvs),
        bool(stack_repeats),
        max(1, int(udim_tiles)),
    )

    try:
        return _check_status_and_extract_uvs(result, face_count)
    finally:
        lib.foil_free_result(result)
