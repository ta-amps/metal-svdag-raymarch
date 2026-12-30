# metal-svdag-raymarch

Self-contained Apple Metal GPU compute implementation and quantitative benchmark of a **bottom-up hash-deduplicating Sparse Voxel Directed Acyclic Graph (SVDAG)** builder (Swift) paired with a **real GPU hierarchical DAG DDA raymarcher** (`shaders/svdag_dda.metal`) verified bit-for-bit against a **brute-force dense 3D 1-bit bitgrid DDA reference** across `64³`, `128³`, and `256³` procedural architectural and fractal voxel scenes.

Built as the sparse volumetric geometry companion to [`ta-amps/fjord-metal`](https://github.com/ta-amps/fjord-metal) and [`ta-amps/metal-cbt-agx`](https://github.com/ta-amps/metal-cbt-agx), this repository implements exact bottom-up canonical octree subtree merging, level-ordered top-down GPU packing (root at word `0`, `popcount`-indexed child pointers), a register-packed `36 B` traversal stack (`uint stack[9]`), and zero-drift mirrored slab ray traversal guaranteeing `0` false hits, `0` false misses, and `0.00e+00` hit-distance divergence against dense grid DDA.

All measurements below were recorded live on **2026-12-30** (`2026-12-30T10:00:19Z`) on an **Intel(R) Iris(TM) Graphics 6000** (`has_unified_memory: true`, `is_low_power: true`, `max_threads_per_threadgroup: 1024`) and written directly into [`benchmarks.json`](benchmarks.json).

---

## Build, Run & Verify

Requires macOS with a Metal GPU, Swift (`swiftc`), and Python 3 (standard library only). Run from the repository root:

```sh
swiftc -O src/main.swift -o metal-svdag-raymarch
./metal-svdag-raymarch --benchmark --out benchmarks.json
python3 test_suite.py
```

`test_suite.py` exports raw serialized SVDAG `uint32` pools, dense 1-bit voxel bitgrids, and raw GPU `RayHit` buffers (`512 × 512 = 262,144` rays) into a temporary directory (auto-cleaned) and independently verifies in pure Python:
- **Bit-for-bit SVDAG decompression parity:** independently walks the flat `uint32` DAG pool back to a dense `N³` 1-bit bitgrid and asserts **`0` mismatched voxels** across `64³` (`262,144` voxels) and `128³` (`2,097,152` voxels) scenes (plus Swift round-trip audit verifying `0` mismatches across all `16,777,216` voxels at `256³`).
- **Topological DAG validity:** confirms root at word `0`, every child pointer strictly forward and in-bounds, and zero cycles.
- **Exact GPU ray-hit parity:** independently unpacks `262,144` raw `RayHit` records for both `svdag_raymarch_kernel` and `dense_dda_raymarch_kernel`, verifying **`0` false hits, `0` false misses, `0` voxel coordinate mismatches, `0` face-normal mismatches, `0` NaN/Inf, and `max_abs_t_error = 0.00e+00`**.

---

## Architecture & Register-Packed Traversal Stack

1. **Bottom-Up Hash-Deduplicating Builder (`src/main.swift`):**
   - **Level `D-1` (`2×2×2` voxel leaf blocks):** every non-empty `2×2×2` leaf is stored as a single `uint32` word holding its 8-bit occupancy mask (at most `255` unique non-empty leaf nodes globally regardless of scene size).
   - **Internal levels `D-2` down to `0`:** each non-empty internal node hashes its `(childMask, child0..child7)` canonical child IDs to merge identical subtrees across the volume, then repacks top-down in level order so the root sits at word `0` for L1 cache locality. Each internal node occupies `1 + popcount(childMask)` `uint32` words.
2. **Compact `36 B` GPU Register Stack (`shaders/svdag_dda.metal`):**
   - Packing each stack frame into a single `uint32` (`(mask << 24) | (nodeOffset & 0x00FFFFFF)`) and recovering parent cell coordinates and octant bits directly from `(cx, cy, cz) & (halfSize << 1)` shrinks the per-thread stack `10×` from `360 B` (`DAGStackFrame[10]`) down to **`36 B` (`uint stack[9]`)**, preventing GPU scratch-memory spills on integrated Metal hardware.
   - Both `svdag_raymarch_kernel` and `dense_dda_raymarch_kernel` evaluate identical mirrored slab planes `(float(plane) - o) * invD` with deterministic tie-breaking, eliminating cumulative `tMax += tDelta` floating-point drift.

---

## Verified Compression & GPU Raymarch Benchmarks (2026-12-30 · `Intel(R) Iris(TM) Graphics 6000`)

Two deterministic procedural scenes at `64³`, `128³`, and `256³`:
- **`colonnade` (~`12.5%` fill):** repeating 4×4 architectural arched cloister bays, coffered floor slab, crenellated cornice, plus an asymmetric central stepped lancet tower and bridge mixing shared and unique subtrees.
- **`menger` (~`14.1%–16.1%` fill):** canonical depth-4 3D Menger Sponge fractal on a solid architectural plinth testing deep self-similarity.

### 1. Memory Footprint & Bottom-Up Hash Deduplication

| Scene | Grid | Solid Fill | Dense 1-Bit Grid | Dense 1-Byte Grid | Standard SVO (Bytes / Nodes) | SVDAG (Bytes / Unique Nodes) | SVDAG vs 1-Bit Grid | SVDAG vs SVO Bytes | SVDAG vs SVO Nodes | CPU Build | Decomp Errors |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`colonnade`** | `64³` | `12.53%` | `32,768 B` | `262,144 B` | `50,620 B` (`6,328`) | **`3,920 B`** (`197`) | **8.36×** | **12.91×** | **32.12×** | `1.28 ms` | `0` |
| **`colonnade`** | `128³` | `12.49%` | `262,144 B` | `2,097,152 B` | `331,820 B` (`41,478`) | **`10,000 B`** (`475`) | **26.21×** | **33.18×** | **87.32×** | `6.23 ms` | `0` |
| **`colonnade`** | `256³` | `12.54%` | `2,097,152 B` (`2.00 MB`) | `16,777,216 B` | `2,502,236 B` (`312,780`) | **`18,304 B`** (`17.88 KB` / `779`) | **114.57×** (`916.59×` vs 1-byte) | **136.70×** | **401.51×** | `47.20 ms` | `0` |
| **`menger`** | `64³` | `16.15%` | `32,768 B` | `262,144 B` | `83,108 B` (`10,389`) | **`3,684 B`** (`207`) | **8.89×** | **22.56×** | **50.19×** | `1.16 ms` | `0` |
| **`menger`** | `128³` | `14.13%` | `262,144 B` | `2,097,152 B` | `563,492 B` (`70,437`) | **`14,396 B`** (`565`) | **18.21×** | **39.14×** | **124.67×** | `5.92 ms` | `0` |
| **`menger`** | `256³` | `15.77%` | `2,097,152 B` (`2.00 MB`) | `16,777,216 B` | `4,062,052 B` (`507,757`) | **`42,048 B`** (`41.06 KB` / `1,527`) | **49.88×** (`399.00×` vs 1-byte) | **96.61×** | **332.52×** | `44.76 ms` | `0` |

### 2. Apple Metal GPU Traversal Speed & Exact Ray Parity (`512 × 512 = 262,144` Primary Rays, Median of `30` Runs)

| Scene | Grid | SVDAG GPU Time | Dense DDA GPU Time | GPU Speedup | SVDAG Throughput | Mean Steps (SVDAG vs Dense) | Step Reduction | Hit Count | False Hits / Misses | Voxel / Normal Mismatches | Max `tHit` Error |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: |
| **`colonnade`** | `64³` | **2.686 ms** (`3.133 ms` wall) | **2.415 ms** (`2.719 ms` wall) | **0.90×** | `97.61 Mrays/s` | `20.27` vs `32.97` | `1.63×` | `233,241` | `0 / 0` | `0 / 0` | `0.00e+00` |
| **`colonnade`** | `128³` | **2.867 ms** (`3.331 ms` wall) | **4.352 ms** (`4.726 ms` wall) | **1.52×** | `91.44 Mrays/s` | `21.59` vs `65.23` | `3.02×` | `232,879` | `0 / 0` | `0 / 0` | `0.00e+00` |
| **`colonnade`** | `256³` | **3.092 ms** (`3.392 ms` wall) | **8.471 ms** (`8.847 ms` wall) | **2.74×** | `84.77 Mrays/s` | `22.62` vs `129.50` | **5.73×** | `232,797` | `0 / 0` | `0 / 0` | `0.00e+00` |
| **`menger`** | `64³` | **1.239 ms** (`1.521 ms` wall) | **1.793 ms** (`2.083 ms` wall) | **1.45×** | `211.53 Mrays/s` | `11.40` vs `28.95` | `2.54×` | `220,621` | `0 / 0` | `0 / 0` | `0.00e+00` |
| **`menger`** | `128³` | **1.483 ms** (`1.780 ms` wall) | **3.219 ms** (`3.530 ms` wall) | **2.17×** | `176.72 Mrays/s` | `12.84` vs `56.84` | `4.43×` | `221,506` | `0 / 0` | `0 / 0` | `0.00e+00` |
| **`menger`** | `256³` | **1.770 ms** (`2.054 ms` wall) | **6.175 ms** (`6.465 ms` wall) | **3.49×** | `148.10 Mrays/s` | `14.09` vs `112.39` | **7.98×** | `221,516` | `0 / 0` | `0 / 0` | `0.00e+00` |

### Key Findings & Engineering Decision Thresholds
1. **Uncompressed SVOs are larger than 1-bit dense grids at `12%–16%` fill; SVDAG deduplication flips the ratio `100×`:** At `256³`, a non-deduplicated SVO consumes `2,502,236 B` (`colonnade`) to `4,062,052 B` (`menger`) — `1.19×–1.94×` larger than the `2,097,152 B` dense 1-bit grid (`0.84×` and `0.52×` compression). Bottom-up hash deduplication collapses `312,780` SVO nodes to `779` unique SVDAG nodes (`18,304 B`, **`114.57×`** vs 1-bit grid, **`136.70×`** vs SVO) on `colonnade` (`7,741.74×` leaf dedup at depth `7`: `270,961 → 35` unique leaves) and `507,757` nodes to `1,527` unique nodes (`42,048 B`, **`49.88×`** vs 1-bit grid, **`96.61×`** vs SVO) on `menger`.
2. **Near-constant `O(log N)` GPU scaling vs linear `O(N)` dense DDA:** Scaling `colonnade` `64×` in volume (`64³ → 256³`) increases SVDAG traversal time by only **`+15.1%`** (`2.686 ms → 3.092 ms`, mean steps `20.27 → 22.62`) because the entire `18,304 B` DAG stays hot in GPU cache, while dense 1-bit DDA degrades **`3.51×`** (`2.415 ms → 8.471 ms`, mean steps `32.97 → 129.50`).
3. **Empirical hardware crossover rule:** At `<= 64³` (`<= 32 KB`), a dense 1-bit bitgrid fits entirely inside L1/L2 cache and beats hierarchical octree traversal on non-uniform geometry (`2.415 ms` vs `2.686 ms`, `0.90×`). At **`>= 128³` (`>= 256 KB`)**, switch to a flat popcount-indexed SVDAG with a packed `36 B` register stack to achieve **`18.21×–114.57×`** memory compression and **`1.52×–3.49×`** GPU raymarch speedup with **`0`** false hits, **`0`** false misses, and **`0.00e+00`** `tHit` divergence.

---

## Repository Contents

- [`shaders/svdag_dda.metal`](shaders/svdag_dda.metal) — Compact 36-byte stack hierarchical SVDAG DDA kernel and exact-slab dense 1-bit grid DDA reference kernel.
- [`src/main.swift`](src/main.swift) — Swift procedural scene generators (`colonnade`, `menger`), bottom-up hash-deduplicating SVDAG builder, round-trip decompressor, and Metal GPU benchmark CLI.
- [`test_suite.py`](test_suite.py) — Independent Python verifier checking bit-exact SVDAG decompression and raw GPU ray-hit parity across `262,144` rays.
- [`benchmarks.json`](benchmarks.json) — Machine-readable 2026-12-30 benchmark report emitted directly by `./metal-svdag-raymarch`.
- [`LICENSE`](LICENSE) — MIT License.
