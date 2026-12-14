# AGENTS.md

## Project Goal
Build a Blender 4.2+ Extension (`blender_addon/`) that wraps `crates/foil-core` via a native C-ABI crate (`crates/foil-ffi`) loaded with Python `ctypes`.

## Hard Rules
- Never modify `crates/foil-core` unless fixing a confirmed bug. Keep `#![forbid(unsafe_code)]` intact there; all `unsafe` FFI code belongs strictly inside `crates/foil-ffi`.
- Target Blender 4.2+ Extension format (`blender_manifest.toml` + `__init__.py`), not legacy `bl_info` only.
- Preserve original quads and n-gons: triangulate a temporary `bmesh` copy for Foil, pass original polygon indices as `faceGroups`, and write resulting UVs back to the active UV loop layer on the original mesh.
- Map Blender edges marked `edge.use_seam == True` into Foil's `forcedSeams` input when the user enables "Respect Existing Seams".

## Verification Loop
After any edit:
1. Run `cargo build --release -p foil-ffi` and copy the compiled library into `blender_addon/bin/`.
2. Run `blender --background --python blender_addon/tests/test_unwrap.py` and verify exit code 0, zero NaN UVs, and all UVs within `[0, 1]`.