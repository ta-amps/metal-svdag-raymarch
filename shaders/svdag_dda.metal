#include <metal_stdlib>
using namespace metal;

// ============================================================================
// metal-svdag-raymarch: Apple Metal GPU Compute Kernels
//   1. svdag_raymarch_kernel  — Hierarchical SVDAG Octree DDA (Kampe et al. 2013
//                               flat popcount-indexed DAG + exact mirrored slabs)
//   2. dense_dda_raymarch_kernel — Brute-force 3D Dense 1-bit Bitgrid DDA
//                               (Amanatides & Woo with exact slab crossings)
// Both kernels share identical ray generation, mirroring, and plane evaluation
// to guarantee bit-for-bit hit-voxel and face-normal parity.
// ============================================================================

struct RaymarchUniforms {
    uint width;
    uint height;
    uint gridDim;       // N = 64, 128, or 256
    uint maxDepth;      // log2(N) = 6, 7, or 8
    float4 camPos;      // xyz = origin in voxel coordinates [0, N]^3
    float4 camRight;    // xyz = camera right vector * tan(fov/2) * aspect
    float4 camUp;       // xyz = camera up vector * tan(fov/2)
    float4 camForward;  // xyz = camera forward unit vector
};

struct RayHit {
    float tHit;         // exact ray hit parameter (-1.0 on miss)
    uint packedVoxel;   // bit 31: hit flag; bits 0..9: vx, 10..19: vy, 20..29: vz
    uint packedNormal;  // 0..5 -> (-X, +X, -Y, +Y, -Z, +Z), 6 = miss
    uint steps;         // traversal step count (DAG steps or dense voxel steps)
};

struct MirroredRay {
    float3 o;
    float3 invD;
    uint mirrorMask;
    float tEnter;
    float tExit;
    uint entryAxis;
    bool valid;
};

static inline MirroredRay make_mirrored_ray(uint2 gid, constant RaymarchUniforms& u) {
    float ndcX = ((float(gid.x) + 0.5f) / float(u.width)) * 2.0f - 1.0f;
    float ndcY = 1.0f - ((float(gid.y) + 0.5f) / float(u.height)) * 2.0f;

    float3 orig = u.camPos.xyz;
    float3 dir = normalize(u.camForward.xyz + ndcX * u.camRight.xyz + ndcY * u.camUp.xyz);

    uint mirrorMask = 0u;
    float N = float(u.gridDim);
    float3 o = orig;
    float3 d = dir;

    if (d.x < 0.0f) { o.x = N - o.x; d.x = -d.x; mirrorMask |= 1u; }
    if (d.y < 0.0f) { o.y = N - o.y; d.y = -d.y; mirrorMask |= 2u; }
    if (d.z < 0.0f) { o.z = N - o.z; d.z = -d.z; mirrorMask |= 4u; }

    // Identical near-zero clamp across both traversers prevents Inf*0 NaNs
    const float EPS = 1e-7f;
    d = max(d, float3(EPS));
    float3 invD = 1.0f / d;

    float3 t0 = (float3(0.0f) - o) * invD;
    float3 t1 = (float3(N) - o) * invD;

    float tBoxEnter = max(t0.x, max(t0.y, t0.z));
    float tEnter = max(0.0f, tBoxEnter);
    float tExit = min(t1.x, min(t1.y, t1.z));

    uint entryAxis = 2u;
    if (t0.x >= t0.y && t0.x >= t0.z) {
        entryAxis = 0u;
    } else if (t0.y >= t0.z) {
        entryAxis = 1u;
    }

    MirroredRay mr;
    mr.o = o;
    mr.invD = invD;
    mr.mirrorMask = mirrorMask;
    mr.tEnter = tEnter;
    mr.tExit = tExit;
    mr.entryAxis = entryAxis;
    mr.valid = (tEnter < tExit);
    return mr;
}

static inline uint pack_voxel_hit(uint x, uint y, uint z, uint N, uint mirrorMask) {
    uint vx = (mirrorMask & 1u) ? (N - 1u - x) : x;
    uint vy = (mirrorMask & 2u) ? (N - 1u - y) : y;
    uint vz = (mirrorMask & 4u) ? (N - 1u - z) : z;
    return 0x80000000u | (vx & 0x3FFu) | ((vy & 0x3FFu) << 10u) | ((vz & 0x3FFu) << 20u);
}

static inline uint pack_face_normal(uint entryAxis, uint mirrorMask) {
    // In mirrored space, rays travel in (+X, +Y, +Z), so entering along axis `a`
    // hits the negative face (-axis). Unmirroring flips sign if bit `a` is set.
    uint isPos = (mirrorMask >> entryAxis) & 1u;
    return entryAxis * 2u + isPos; // 0:-X, 1:+X, 2:-Y, 3:+Y, 4:-Z, 5:+Z
}

// ============================================================================
// KERNEL 1: Hierarchical SVDAG Octree DDA Traversal
// Flat uint32 pool layout (level-ordered top-down, root at index 0):
//   - Internal node at `off`:
//       dagNodes[off] = 8-bit childMask (bits 0..7)
//       dagNodes[off + 1 + popcount(mask & ((1<<oct)-1))] = child word offset
//   - Leaf node (level D-1, representing a 2x2x2 voxel block) at `off`:
//       dagNodes[off] = 8-bit voxel occupancy mask (no child pointers)
// ============================================================================

// Compact 1-word register stack: bits 0..23 = nodeOffset (<16M words), bits 24..31 = 8-bit childMask.
// Parent (cx, cy, cz, ox, oy, oz) are recovered bit-exactly from child (cx, cy, cz) & (halfSize << 1),
// slashing per-thread stack footprint 10x (36 bytes vs 360 bytes) to avoid GPU scratch spills.

kernel void svdag_raymarch_kernel(
    device const uint* dagNodes [[buffer(0)]],
    device RayHit* outHits [[buffer(1)]],
    constant RaymarchUniforms& u [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pixelIdx = gid.y * u.width + gid.x;

    MirroredRay mr = make_mirrored_ray(gid, u);
    RayHit res;
    res.tHit = -1.0f;
    res.packedVoxel = 0u;
    res.packedNormal = 6u;
    res.steps = 0u;

    if (!mr.valid) {
        outHits[pixelIdx] = res;
        return;
    }

    const uint N = u.gridDim;
    const float3 o = mr.o;
    const float3 invD = mr.invD;
    const uint mirrorMask = mr.mirrorMask;

    uint nodeOffset = 0u;
    uint mask = dagNodes[0] & 0xFFu;
    if (mask == 0u) {
        outHits[pixelIdx] = res;
        return;
    }

    uint cx = 0u, cy = 0u, cz = 0u;
    uint halfSize = N >> 1u;
    float tCur = mr.tEnter;
    uint entryAxis = mr.entryAxis;

    float tmx = (float(cx + halfSize) - o.x) * invD.x;
    float tmy = (float(cy + halfSize) - o.y) * invD.y;
    float tmz = (float(cz + halfSize) - o.z) * invD.z;
    uint ox = (tCur >= tmx) ? 1u : 0u;
    uint oy = (tCur >= tmy) ? 1u : 0u;
    uint oz = (tCur >= tmz) ? 1u : 0u;

    uint stack[9];
    uint sp = 0u;
    uint steps = 0u;
    const uint maxSteps = N * 6u + 64u;

    while (steps < maxSteps) {
        steps += 1u;
        uint localOct = ox | (oy << 1u) | (oz << 2u);
        uint dagOct = localOct ^ mirrorMask;

        if (((mask >> dagOct) & 1u) != 0u) {
            if (halfSize == 1u) {
                // Reached 1x1x1 solid voxel at level D-1
                res.tHit = tCur;
                res.packedVoxel = pack_voxel_hit(cx + ox, cy + oy, cz + oz, N, mirrorMask);
                res.packedNormal = pack_face_normal(entryAxis, mirrorMask);
                res.steps = steps;
                outHits[pixelIdx] = res;
                return;
            }

            // Push compact 32-bit parent frame and descend into occupied child octant
            stack[sp] = (nodeOffset & 0x00FFFFFFu) | (mask << 24u);
            sp += 1u;

            uint childRank = popcount(mask & ((1u << dagOct) - 1u));
            nodeOffset = dagNodes[nodeOffset + 1u + childRank];
            mask = dagNodes[nodeOffset] & 0xFFu;

            cx |= ox * halfSize;
            cy |= oy * halfSize;
            cz |= oz * halfSize;
            halfSize >>= 1u;

            float smx = (float(cx + halfSize) - o.x) * invD.x;
            float smy = (float(cy + halfSize) - o.y) * invD.y;
            float smz = (float(cz + halfSize) - o.z) * invD.z;
            ox = (tCur >= smx) ? 1u : 0u;
            oy = (tCur >= smy) ? 1u : 0u;
            oz = (tCur >= smz) ? 1u : 0u;
            continue;
        }

        // Empty octant: leap across the entire `halfSize`-wide cell in one DDA step
        float ex = (float(cx + (ox + 1u) * halfSize) - o.x) * invD.x;
        float ey = (float(cy + (oy + 1u) * halfSize) - o.y) * invD.y;
        float ez = (float(cz + (oz + 1u) * halfSize) - o.z) * invD.z;

        if (ex <= ey && ex <= ez) {
            tCur = ex;
            entryAxis = 0u;
            ox += 1u;
        } else if (ey <= ez) {
            tCur = ey;
            entryAxis = 1u;
            oy += 1u;
        } else {
            tCur = ez;
            entryAxis = 2u;
            oz += 1u;
        }

        // Pop ancestors whose child bounds were exited along `entryAxis`
        while (ox > 1u || oy > 1u || oz > 1u) {
            if (sp == 0u) {
                res.steps = steps;
                outHits[pixelIdx] = res;
                return;
            }
            sp -= 1u;
            uint packed = stack[sp];
            nodeOffset = packed & 0x00FFFFFFu;
            mask = packed >> 24u;

            halfSize <<= 1u;
            ox = ((cx & halfSize) != 0u) ? 1u : 0u;
            oy = ((cy & halfSize) != 0u) ? 1u : 0u;
            oz = ((cz & halfSize) != 0u) ? 1u : 0u;
            cx &= ~halfSize;
            cy &= ~halfSize;
            cz &= ~halfSize;

            if (entryAxis == 0u) ox += 1u;
            else if (entryAxis == 1u) oy += 1u;
            else oz += 1u;
        }
    }

    res.steps = steps;
    outHits[pixelIdx] = res;
}

// ============================================================================
// KERNEL 2: Brute-Force Dense 3D 1-Bit Grid DDA Reference
// ============================================================================

kernel void dense_dda_raymarch_kernel(
    device const uint* denseBits [[buffer(0)]],
    device RayHit* outHits [[buffer(1)]],
    constant RaymarchUniforms& u [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pixelIdx = gid.y * u.width + gid.x;

    MirroredRay mr = make_mirrored_ray(gid, u);
    RayHit res;
    res.tHit = -1.0f;
    res.packedVoxel = 0u;
    res.packedNormal = 6u;
    res.steps = 0u;

    if (!mr.valid) {
        outHits[pixelIdx] = res;
        return;
    }

    const uint N = u.gridDim;
    const float3 o = mr.o;
    const float3 invD = mr.invD;
    const uint mirrorMask = mr.mirrorMask;

    float tCur = mr.tEnter;
    uint entryAxis = mr.entryAxis;

    // Exact binary-split initialization matching SVDAG octree plane comparisons
    uint x = 0u, y = 0u, z = 0u;
    for (uint h = N >> 1u; h >= 1u; h >>= 1u) {
        if (tCur >= (float(x + h) - o.x) * invD.x) x += h;
        if (tCur >= (float(y + h) - o.y) * invD.y) y += h;
        if (tCur >= (float(z + h) - o.z) * invD.z) z += h;
    }

    uint steps = 0u;
    while (x < N && y < N && z < N) {
        steps += 1u;
        uint vx = (mirrorMask & 1u) ? (N - 1u - x) : x;
        uint vy = (mirrorMask & 2u) ? (N - 1u - y) : y;
        uint vz = (mirrorMask & 4u) ? (N - 1u - z) : z;
        uint bitIdx = (vz * N + vy) * N + vx;

        if (((denseBits[bitIdx >> 5u] >> (bitIdx & 31u)) & 1u) != 0u) {
            res.tHit = tCur;
            res.packedVoxel = 0x80000000u | (vx & 0x3FFu) | ((vy & 0x3FFu) << 10u) | ((vz & 0x3FFu) << 20u);
            res.packedNormal = pack_face_normal(entryAxis, mirrorMask);
            res.steps = steps;
            outHits[pixelIdx] = res;
            return;
        }

        // Exact plane intersection (zero cumulative tMax += tDelta float drift)
        float ex = (float(x + 1u) - o.x) * invD.x;
        float ey = (float(y + 1u) - o.y) * invD.y;
        float ez = (float(z + 1u) - o.z) * invD.z;

        if (ex <= ey && ex <= ez) {
            tCur = ex;
            entryAxis = 0u;
            x += 1u;
        } else if (ey <= ez) {
            tCur = ey;
            entryAxis = 1u;
            y += 1u;
        } else {
            tCur = ez;
            entryAxis = 2u;
            z += 1u;
        }
    }

    res.steps = steps;
    outHits[pixelIdx] = res;
}
