# foil

`foil` unwraps a 3D mesh into a UV atlas. You give it triangles. It chooses the seams, flattens each piece and packs the pieces into one square texture.

`foil` is written in Rust. It runs as a library, a command line tool and a WebAssembly module with no JavaScript dependencies. [CodePawl](https://codepawl.com) makes it.

![Seams and UV layout on the spot mesh, xatlas against foil](docs/qa/spot_compare.png)

## What it does

- It hides seams. `foil` puts cuts in creases and in places that a viewer rarely sees.
- It packs the atlas tightly. Small islands go into the holes of large islands.
- It accepts broken meshes. Triangle soups, non-manifold edges and pinched vertices all unwrap.
- It keeps your quads whole when you pass one polygon ID for each triangle.
- It keeps the seams that you force.
- It gives the same charts for a small mesh and a large mesh. `foil` scales each mesh to one size before it unwraps.
- It joins vertices that sit at exactly the same place. A mesh that an exporter split at each face still unwraps into whole islands.

On the 12 test meshes, no triangle flips and each island stays inside the `0` to `1` square.

## Use the command line tool

1. Build the workspace: `cargo build --release`.
2. Unwrap a mesh: `./target/release/foil --input mesh.obj --output out.obj`.

The tool writes `out.obj` with packed texture coordinates.

| Flag | Default | Effect |
| --- | ---: | --- |
| `--margin-px` | `4` | Gap between islands, in pixels of the texture size. The largest gap is 16 pixels at `1024`. |
| `--res` | `1024` | Texture size that you bake at. `foil` scales the gap to match it. |
| `--sd-limit` | `4.2` | Stretch limit. `foil` splits an island that stretches more than this value. |
| `--no-weld` | off | Keep vertices at the same place apart. `foil` then cuts between them. |
| `--stats` | none | Path of a JSON file for the chart count and the time of each stage. |

## Use the WebAssembly module

1. Add the target: `rustup target add wasm32-unknown-unknown`.
2. Build the module: `cargo build --release -p foil-wasm --target wasm32-unknown-unknown`.
3. Download the test meshes: `uv run python bench/fetch_benchmark.py`.
4. Run the tests: `node --test wasm/test_wasm.mjs`. The summary prints `pass 3`.

The build writes `target/wasm32-unknown-unknown/release/foil_wasm.wasm`, a file of 331 KB.

```js
import { readFile } from "node:fs/promises";
import { loadFoilWasm } from "./wasm/foil.mjs";

const wasmBytes = await readFile("target/wasm32-unknown-unknown/release/foil_wasm.wasm");
const { unwrapAndPack } = await loadFoilWasm(wasmBytes);

const result = unwrapAndPack({
  positions, // Float32Array, three numbers for each vertex
  faces, // Uint32Array, three vertex indices for each triangle
  marginPx: 4,
  resolution: 1024,
});
```

| Option | Default | Effect |
| --- | ---: | --- |
| `marginPx` | `4` | Gap between islands, in pixels of `resolution`. The largest gap is 16 pixels at `1024`. |
| `resolution` | `1024` | Texture size that you bake at. |
| `sdLimit` | `4.2` | Stretch limit before `foil` splits an island. |
| `fast` | `false` | Preview mode. It casts fewer rays and tries fewer positions for each island. |
| `forcedSeams` | `null` | Pairs of vertex indices. `foil` cuts along each pair. |
| `faceGroups` | `null` | One polygon ID for each triangle. `foil` does not cut inside a polygon. |

The module always joins vertices that sit at exactly the same place. The result keeps your vertex indices.

If a position is `NaN` or infinite, or an index points outside the mesh, `unwrapAndPack` throws an error that names the element.

## Results against xatlas

We ran `foil` and `xatlas 0.0.11` on the same 12 meshes. The set has organic models, CAD parts, game assets and two noisy triangle soups.

| Mean of 12 meshes | `xatlas 0.0.11` | `foil` |
| --- | ---: | ---: |
| Atlas area in use | 55.4% | 59.9% |
| Overlapping area | 0.02% | 0.00% |
| Flipped triangles | 0 | 0 |
| Charts | 477.83 | 472.00 |
| Seam length | 29.550 | 29.060 |
| Seam visibility (lower is better) | 0.682 | 0.674 |
| Seams on creases | 75.6% | 64.1% |
| Stretch, mean (95th percentile) | 2.015 (2.101) | 2.071 (2.370) |
| Time for each mesh | 533.7 ms | 255.0 ms |

`foil` uses more of the atlas, runs faster and has less overlap. Chart count and seam length are close. `xatlas` puts more seams on creases and stretches a little less.

The benchmark counts vertices at exactly the same place as one vertex, for both tools.

Four meshes show the largest differences:

- `spot`: `foil` makes 5 charts and `xatlas` makes 50.
- `robot_expressive`: `foil` makes 433 charts and `xatlas` makes 664.
- `rocker_arm`: `foil` fills 70.4% of the atlas with 20 charts. `xatlas` fills 53.8% with 47 charts.
- `cad_enclosure`: `foil` fills 87.0% of the atlas and `xatlas` fills 76.8%.

![Seams and UV layout on the fandisk mesh](docs/qa/fandisk_compare.png)

![Seams and UV layout on the rocker arm mesh](docs/qa/rocker_arm_compare.png)

### Run the benchmark

1. Install the Python dependencies: `uv sync`.
2. Download the test meshes: `uv run python bench/fetch_benchmark.py`.
3. Run the benchmark: `uv run python bench/run_bench.py --method foil --tag my_run`.

The run prints one row for each mesh and writes `results/my_run.json`.

## How it works

1. Clean the mesh. `foil` scales the mesh to a radius of 1 and joins vertices at the same place. Then it splits pinched vertices and joins only the faces that agree on direction.
2. Score each edge. `foil` casts 24 rays from the edge and counts how many escape. A hidden edge or a sharp crease is a cheap place to cut.
3. Cut the mesh into charts along the cheap edges.
4. Flatten each chart with SLIM, which keeps stretch low. If a chart overlaps itself or stretches too much, `foil` splits it and flattens the halves.
5. Pack the charts. `foil` tries up to 8 rotations for each chart on a 1024 by 1024 grid. It keeps the tightest fit.

## Blender Extension (AutoUV)

This fork extends `crates/foil-core` and adds a C-ABI native library (`crates/foil-ffi`) plus a Blender 4.2+ Extension (`blender_addon/`, packaged as `AutoUV`).

### Key Upgrades
- **Solver (`crates/foil-core`)**: Organic quad-loop & anatomical branch segmentation (`organic.rs`), shared quad-loop topology routing & coaxial tube merging (`quad_loops.rs`), bevel-aware hard-surface cap separation, quad-strip rectification, island-count control (`min_island_faces`, `target_islands`, `join_islands`, `seam_bias`), X-symmetry seam bias, up to 8K resolution margin scaling, and UDIM tile packing (`FILL_TILES`, `BY_MATERIAL`, `BY_OBJECT`).
- **Native FFI (`crates/foil-ffi`)**: C-ABI `cdylib` (`foil_ffi.dll` / `.so` / `.dylib`) called via Python `ctypes` with `numpy`.
- **Blender Addon (`blender_addon/`)**:
  - **Organic**, **Hard Surface**, and **Classic (Legacy)** unwrap modes plus fast **Preview Seams**.
  - **Pick Islands On Model** modal in the 3D Viewport with **Join Selected**, **Split Selected** (best-split solver), and **Straighten Selected**.
  - **3D UV Edit Mode** with UV-only `G`/`R`/`S` transforms + proportional editing, 3D tangent-plane transform gizmos, and **Grab / Relax / Pinch / Expand** 3D UV sculpt brushes.
  - UV checker toggle, distortion overlay, island parts overlay, and UDIM tile support.

### Build & Test the Blender Extension

1. Build the native FFI library and copy it into `blender_addon/bin/` (Windows PowerShell):
   ```powershell
   cargo build --release -p foil-ffi
   Copy-Item target\release\foil_ffi.dll blender_addon\bin\foil_ffi.dll -Force
   ```
   (On Linux/macOS, copy `libfoil_ffi.so` / `libfoil_ffi.dylib` into `blender_addon/bin/`.)
2. Run the headless Blender verification suite:
   ```powershell
   blender --background --python blender_addon/tests/test_unwrap.py
   ```
3. Package the Blender extension:
   ```powershell
   blender --command extension build --source-dir blender_addon --output-filepath AUTOUV.zip
   ```

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/foil-core` | The library. It has no `unsafe` code. |
| `crates/foil-cli` | The `foil` command line tool. |
| `crates/foil-wasm` | The WebAssembly bindings. |
| `crates/foil-ffi` | C-ABI dynamic library (`cdylib`) for Python/Blender integration. |
| `blender_addon/` | `AutoUV` Blender 4.2+ Extension (UI, operators, 3D UV edit/sculpt, tests). |
| `wasm/foil.mjs` | The JavaScript loader for browsers and Node. |
| `bench/` | The benchmark runner, the metrics and the picture renderer. |
| `results/` | One JSON report for each release and for the `xatlas` baseline. |
| `decisions.tsv` | A log of each optimization that we kept or reverted. |

## License

MIT. See [LICENSE](LICENSE).
