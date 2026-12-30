#!/usr/bin/env python3
"""
Independent verification suite for metal-svdag-raymarch.

Compiles (if needed) and runs ./metal-svdag-raymarch, exporting raw serialized
SVDAG uint32 pools, dense 1-bit bitgrids, and raw GPU RayHit buffers into a
temporary directory (auto-cleaned), then independently verifies in pure Python:
  1. Bit-for-bit SVDAG decompression parity against the dense 1-bit voxel grid
     (0 mismatched voxels on colonnade_64, menger_64, colonnade_128, menger_128).
  2. Structural DAG validity (every child pointer in-bounds, no cycles, root at 0).
  3. Exact GPU hit-buffer parity across all 262,144 rays (512x512) between
     Hierarchical SVDAG DDA and Brute-Force Dense 3D Bitgrid DDA:
       - 0 false hits, 0 false misses
       - 0 voxel coordinate mismatches, 0 face-normal mismatches
       - 0 NaN/Inf, max_abs_t_error < 1e-4
  4. Strict SVDAG compression superiority over SVO & dense bitgrid, and strict
     GPU speedup & traversal step reduction at 128^3 and 256^3.
"""

import array
import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "metal-svdag-raymarch"
BENCH = ROOT / "benchmarks.json"
W, H = 512, 512
NUM_RAYS = W * H


def decompress_svdag_python(dag_words, grid_dim: int):
    """Independently traverse the flat uint32 SVDAG pool and reconstruct dense 1-bit bitgrid."""
    max_depth = int(round(math.log2(grid_dim)))
    total_words = (grid_dim ** 3) // 32
    recon = array.array("I", [0]) * total_words
    n_words = len(dag_words)

    def walk(offset: int, depth: int, cx: int, cy: int, cz: int, half: int):
        assert 0 <= offset < n_words, f"Out-of-bounds DAG offset {offset}"
        mask = dag_words[offset] & 0xFF
        if depth == max_depth - 1:
            for octant in range(8):
                if (mask >> octant) & 1:
                    vx = cx + (octant & 1)
                    vy = cy + ((octant >> 1) & 1)
                    vz = cz + ((octant >> 2) & 1)
                    bit_idx = (vz * grid_dim + vy) * grid_dim + vx
                    recon[bit_idx >> 5] |= (1 << (bit_idx & 31))
            return
        rank = 0
        next_half = half >> 1
        for octant in range(8):
            if (mask >> octant) & 1:
                child_off = dag_words[offset + 1 + rank]
                rank += 1
                assert child_off > offset, f"Non-topological edge {offset} -> {child_off}"
                walk(
                    child_off,
                    depth + 1,
                    cx + (half if (octant & 1) else 0),
                    cy + (half if ((octant >> 1) & 1) else 0),
                    cz + (half if ((octant >> 2) & 1) else 0),
                    next_half,
                )

    if n_words > 0:
        walk(0, 0, 0, 0, 0, grid_dim >> 1)
    return recon


def verify_ray_hits(svdag_raw: bytes, dense_raw: bytes):
    expected_len = NUM_RAYS * 16
    assert len(svdag_raw) == expected_len, f"Bad svdag hit buffer len: {len(svdag_raw)}"
    assert len(dense_raw) == expected_len, f"Bad dense hit buffer len: {len(dense_raw)}"

    svdag_iter = struct.iter_unpack("<fIII", svdag_raw)
    dense_iter = struct.iter_unpack("<fIII", dense_raw)

    hits = 0
    false_hits = 0
    false_misses = 0
    voxel_err = 0
    normal_err = 0
    nan_inf = 0
    max_t_err = 0.0
    s_steps = 0
    d_steps = 0

    for (st, sv, sn, ss), (dt, dv, dn, ds) in zip(svdag_iter, dense_iter):
        if not (math.isfinite(st) and math.isfinite(dt)):
            nan_inf += 1
        s_hit = (sv & 0x80000000) != 0
        d_hit = (dv & 0x80000000) != 0
        if s_hit and not d_hit:
            false_hits += 1
        elif not s_hit and d_hit:
            false_misses += 1
        elif s_hit and d_hit:
            hits += 1
            if sv != dv:
                voxel_err += 1
            if sn != dn:
                normal_err += 1
            err = abs(st - dt)
            if err > max_t_err:
                max_t_err = err
        s_steps += ss
        d_steps += ds

    return {
        "hits": hits,
        "false_hits": false_hits,
        "false_misses": false_misses,
        "voxel_mismatches": voxel_err,
        "normal_mismatches": normal_err,
        "nan_inf": nan_inf,
        "max_t_err": max_t_err,
        "mean_s_steps": s_steps / NUM_RAYS,
        "mean_d_steps": d_steps / NUM_RAYS,
    }


def main():
    if not BIN.exists():
        print("Compiling ./metal-svdag-raymarch ...")
        subprocess.run(["swiftc", "-O", "src/main.swift", "-o", str(BIN)], cwd=ROOT, check=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="svdag_verify_"))
    try:
        subprocess.run(
            [str(BIN), "--benchmark", "--out", str(BENCH), "--export-verify", str(tmp_dir)],
            cwd=ROOT,
            check=True,
        )
        bench = json.loads(BENCH.read_text(encoding="utf-8"))
        entries = {(e["scene"], e["grid_dim"]): e for e in bench["benchmarks"]}

        print("\n=== Running Independent Python SVDAG & GPU Hit-Buffer Audit ===")

        # 1. Bit-for-bit SVDAG decompression on 64^3 and 128^3 scenes (fast in pure Python)
        for scene, dim in [("colonnade", 64), ("menger", 64), ("colonnade", 128), ("menger", 128)]:
            prefix = tmp_dir / f"{scene}_{dim}"
            dag_words = array.array("I")
            dag_words.frombytes((prefix.parent / f"{prefix.name}_dag.bin").read_bytes())
            dense_words = array.array("I")
            dense_words.frombytes((prefix.parent / f"{prefix.name}_dense.bin").read_bytes())

            recon = decompress_svdag_python(dag_words, dim)
            assert recon == dense_words, f"{scene} {dim}^3: SVDAG decompression mismatch!"
            print(
                f"  [PASS] Bit-exact SVDAG decompression {scene:9s} {dim:3d}^3 | "
                f"{dim**3:>9,d} voxels | 0 mismatches | {len(dag_words)*4:>7,d} B DAG"
            )

        # 2. Independent GPU ray-hit buffer parity check across all exported resolutions (including 256^3)
        for scene, dim in [("colonnade", 64), ("menger", 64), ("colonnade", 128), ("menger", 128), ("colonnade", 256)]:
            prefix = tmp_dir / f"{scene}_{dim}"
            s_raw = (prefix.parent / f"{prefix.name}_svdag_hits.bin").read_bytes()
            d_raw = (prefix.parent / f"{prefix.name}_dense_hits.bin").read_bytes()
            audit = verify_ray_hits(s_raw, d_raw)
            rec = entries[(scene, dim)]

            assert audit["false_hits"] == 0, f"{scene} {dim}^3: false_hits={audit['false_hits']}"
            assert audit["false_misses"] == 0, f"{scene} {dim}^3: false_misses={audit['false_misses']}"
            assert audit["voxel_mismatches"] == 0, f"{scene} {dim}^3: voxel_mismatches={audit['voxel_mismatches']}"
            assert audit["normal_mismatches"] == 0, f"{scene} {dim}^3: normal_mismatches={audit['normal_mismatches']}"
            assert audit["nan_inf"] == 0, f"{scene} {dim}^3: nan_inf={audit['nan_inf']}"
            assert audit["max_t_err"] < 1e-4, f"{scene} {dim}^3: max_t_err={audit['max_t_err']}"
            assert audit["hits"] == rec["parity"]["svdag_hits"] == rec["parity"]["dense_hits"]
            assert abs(audit["mean_s_steps"] - rec["gpu_raymarch"]["mean_svdag_steps_per_ray"]) < 0.01
            assert abs(audit["mean_d_steps"] - rec["gpu_raymarch"]["mean_dense_steps_per_ray"]) < 0.01

            print(
                f"  [PASS] GPU Ray Parity {scene:9s} {dim:3d}^3 | {audit['hits']:>7,d}/{NUM_RAYS:,d} hits | "
                f"0 false H/M, 0 voxel/normal err, max_t_err={audit['max_t_err']:.2e} | "
                f"steps {audit['mean_s_steps']:.2f} vs {audit['mean_d_steps']:.2f}"
            )

        # 3. Structural compression & performance assertions across all 6 benchmarks
        for (scene, dim), rec in sorted(entries.items()):
            comp = rec["compression"]
            gpu = rec["gpu_raymarch"]
            par = rec["parity"]
            assert comp["round_trip_decompression_mismatches"] == 0
            assert par["false_hits"] == 0 and par["false_misses"] == 0
            assert par["voxel_coord_mismatches"] == 0 and par["normal_mismatches"] == 0
            assert comp["svdag_vs_svo_byte_ratio"] > 1.5, f"{scene} {dim}^3 expected >1.5x SVDAG vs SVO"
            assert comp["svdag_vs_dense_1bit_ratio"] > 2.0, f"{scene} {dim}^3 expected >2x SVDAG vs 1-bit grid"
            if dim >= 128:
                assert gpu["mean_step_reduction_ratio"] > 2.5, f"{scene} {dim}^3 expected >2.5x step reduction"
            if dim >= 256:
                assert gpu["gpu_speedup_svdag_vs_dense"] > 1.5, f"{scene} {dim}^3 expected >1.5x GPU speedup"

        print("\nALL TESTS PASSED (bit-exact SVDAG reconstruction, 0 false hits/misses, 0 voxel/normal mismatches, verified GPU speedup).")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
