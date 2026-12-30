import Foundation
import Metal
import simd

// ============================================================================
// metal-svdag-raymarch
// Bottom-up Hash-Deduplicating Sparse Voxel Directed Acyclic Graph (SVDAG)
// Builder (Swift) + Real Apple Metal GPU Hierarchical DAG DDA Raymarcher vs.
// Brute-Force Dense 3D Bitgrid DDA Reference across 64^3, 128^3, and 256^3.
// ============================================================================

struct RaymarchUniforms {
    var width: UInt32
    var height: UInt32
    var gridDim: UInt32
    var maxDepth: UInt32
    var camPos: SIMD4<Float>
    var camRight: SIMD4<Float>
    var camUp: SIMD4<Float>
    var camForward: SIMD4<Float>
}

struct RayHit {
    var tHit: Float
    var packedVoxel: UInt32
    var packedNormal: UInt32
    var steps: UInt32
}

struct InternalNodeKey: Hashable {
    var mask: UInt8
    var c0: UInt32
    var c1: UInt32
    var c2: UInt32
    var c3: UInt32
    var c4: UInt32
    var c5: UInt32
    var c6: UInt32
    var c7: UInt32
}

struct LevelStats {
    let depth: Int
    let svoNodes: Int
    let dagUniqueNodes: Int
}

struct SVDAGBuildResult {
    let sceneName: String
    let gridDim: Int
    let maxDepth: Int
    let totalVoxels: Int
    let solidVoxels: Int
    let denseBits: [UInt32]
    let dagWords: [UInt32]
    let svoTotalNodes: Int
    let svoInternalNodes: Int
    let svoLeafNodes: Int
    let svoTotalWords: Int
    let dagUniqueNodes: Int
    let dagUniqueInternalNodes: Int
    let dagUniqueLeafNodes: Int
    let dagTotalWords: Int
    let levelStats: [LevelStats]
    let sceneGenMs: Double
    let buildMs: Double
    let roundTripMismatches: Int
}

func round2(_ x: Double) -> Double { (x * 100.0).rounded() / 100.0 }
func round4(_ x: Double) -> Double { (x * 10000.0).rounded() / 10000.0 }
func round6(_ x: Double) -> Double { (x * 1000000.0).rounded() / 1000000.0 }

// ============================================================================
// PROCEDURAL VOXEL SCENES
// 1. "colonnade": Architectural arched cloister courtyard — power-of-2 aligned
//    colonnade bays, ribbed groin-like arches, coffered floor & cornice, plus
//    asymmetric central stepped tower & bridge so subtrees mix shared & unique.
// 2. "menger": 3D Menger Sponge fractal (depth 4) on a stepped architectural
//    plinth — extreme self-similarity testing maximum SVDAG deduplication.
// ============================================================================

func generateDenseScene(scene: String, gridDim N: Int) -> (bits: [UInt32], solidCount: Int, genMs: Double) {
    let t0 = CFAbsoluteTimeGetCurrent()
    let totalVoxels = N * N * N
    var bits = [UInt32](repeating: 0, count: (totalVoxels + 31) / 32)
    var solid = 0

    if scene == "colonnade" {
        let bay = max(N / 4, 8) // 4x4 power-of-two bays: 16 at 64, 32 at 128, 64 at 256
        let floorH = max(N / 16, 3)
        let roofY0 = N - max(N / 8, 6)
        let roofY1 = N - max(N / 16, 3)
        let colHalf = max(bay / 8, 2)
        let archR = Double(bay) * 0.40
        let archCy = Double(roofY0) - archR * 0.55
        let halfN = N / 2
        let spireHalf = max(N / 10, 4)

        for z in 0..<N {
            let lz = z % bay
            let dzCol = min(lz, bay - 1 - lz)
            let onBorderZ = (z < bay || z >= N - bay)
            let az = Double(lz) - Double(bay - 1) * 0.5

            for y in 0..<N {
                let isFloor = (y < floorH)
                let isPlinth = (y == floorH) && ((z % 4 == 0) || (z % 4 == 3))
                let isRoofBand = (y >= roofY0 && y < roofY1)
                let isCornice = (y == roofY1)
                let dyArch = Double(y) - archCy
                let dyArchSq = dyArch * dyArch

                for x in 0..<N {
                    var occ = false

                    // Coffered floor slab with repeating sunken panels
                    if isFloor {
                        let lx = x % bay
                        let sunken = (y == floorH - 1) && (lx >= colHalf + 1 && lx < bay - colHalf - 1) && (lz >= colHalf + 1 && lz < bay - colHalf - 1)
                        occ = !sunken
                    } else if isPlinth {
                        let lx = x % bay
                        let dxCol = min(lx, bay - 1 - lx)
                        if dxCol < colHalf + 1 && dzCol < colHalf + 1 { occ = true }
                    }

                    // Repeating perimeter colonnade bays (4x4 outer ring)
                    if !occ && (onBorderZ || x < bay || x >= N - bay) && y < roofY1 {
                        let lx = x % bay
                        let dxCol = min(lx, bay - 1 - lx)
                        // Corner pillars in each bay
                        if dxCol < colHalf && dzCol < colHalf {
                            occ = true
                        }
                        // Arched spandrel beams connecting columns
                        if !occ && isRoofBand {
                            let inWallX = (dxCol < colHalf)
                            let inWallZ = (dzCol < colHalf)
                            if inWallX || inWallZ {
                                occ = true
                            }
                        } else if !occ && y >= Int(archCy) && y < roofY0 {
                            let ax = Double(lx) - Double(bay - 1) * 0.5
                            if dzCol < colHalf && (ax * ax + dyArchSq) >= archR * archR {
                                occ = true
                            } else if dxCol < colHalf && (az * az + dyArchSq) >= archR * archR {
                                occ = true
                            }
                        }
                    }

                    // Crenellated cornice rail
                    if !occ && isCornice && (onBorderZ || x < bay || x >= N - bay) {
                        let lx = x % bay
                        let dxCol = min(lx, bay - 1 - lx)
                        if (dxCol < colHalf || dzCol < colHalf) && (((x / max(colHalf, 2)) + (z / max(colHalf, 2))) % 2 == 0) {
                            occ = true
                        }
                    }

                    // Asymmetric central stepped obelisk & diagonal catwalk (breaks pure periodicity)
                    if !occ {
                        let sx = abs(x - halfN)
                        let sz = abs(z - halfN)
                        let tierH = (N * 3) / 4
                        if y < tierH {
                            let taper = max(2, spireHalf - (y * spireHalf) / max(tierH + 8, 1))
                            if sx < taper && sz < taper {
                                // Carve narrow vertical lancet windows through the central tower
                                let win = (y > floorH + 3 && y < tierH - 4) && ((sx < max(taper / 3, 1)) || (sz < max(taper / 3, 1))) && ((y % 6) < 4)
                                if !win { occ = true }
                            }
                        }
                        // Single asymmetric stepped bridge from +X colonnade to central tower
                        let bridgeY = N / 3
                        if x >= halfN && x < N - bay && abs(z - (halfN - 2)) <= max(colHalf / 2, 1) {
                            if y == bridgeY || (y == bridgeY + 1 && (x % 4) == 0) {
                                occ = true
                            }
                        }
                    }

                    if occ {
                        let idx = (z * N + y) * N + x
                        bits[idx >> 5] |= (UInt32(1) << (idx & 31))
                        solid += 1
                    }
                }
            }
        }
    } else if scene == "menger" {
        // Canonical 3D Menger Sponge carved inside an embedded cube + thin floor plinth
        let pad = N / 8
        let span = N - 2 * pad
        for z in 0..<N {
            for y in 0..<N {
                for x in 0..<N {
                    var occ = false
                    if y < max(pad / 3, 2) && x >= pad && x < N - pad && z >= pad && z < N - pad {
                        occ = true
                    } else if x >= pad && x < N - pad && y >= pad && y < N - pad && z >= pad && z < N - pad {
                        var px = Double(x - pad) / Double(span)
                        var py = Double(y - pad) / Double(span)
                        var pz = Double(z - pad) / Double(span)
                        occ = true
                        for _ in 0..<4 {
                            px *= 3.0; py *= 3.0; pz *= 3.0
                            let ix = Int(px) % 3
                            let iy = Int(py) % 3
                            let iz = Int(pz) % 3
                            let midCount = (ix == 1 ? 1 : 0) + (iy == 1 ? 1 : 0) + (iz == 1 ? 1 : 0)
                            if midCount >= 2 {
                                occ = false
                                break
                            }
                        }
                    }
                    if occ {
                        let idx = (z * N + y) * N + x
                        bits[idx >> 5] |= (UInt32(1) << (idx & 31))
                        solid += 1
                    }
                }
            }
        }
    } else {
        fatalError("Unknown scene: \(scene)")
    }

    let genMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    return (bits, solid, genMs)
}

// ============================================================================
// BOTTOM-UP HASH-DEDUPLICATING SVDAG BUILDER
// Level D-1 = 2x2x2 leaf masks (at most 255 unique non-empty nodes globally)
// Levels D-2..0 = internal octree nodes deduplicated via canonical child IDs
// Repacked top-down (level 0 root at offset 0) into flat [UInt32] GPU pool.
// ============================================================================

func buildSVDAG(sceneName: String, gridDim N: Int, denseBits: [UInt32], solidVoxels: Int, sceneGenMs: Double) -> SVDAGBuildResult {
    let t0 = CFAbsoluteTimeGetCurrent()
    let maxDepth = Int(round(log2(Double(N))))
    let emptyID = UInt32.max

    // Level-local node storage for top-down repacking
    var levelMasks = [[UInt8]](repeating: [], count: maxDepth)
    var levelChildren = [[[UInt32]]](repeating: [], count: maxDepth)
    var svoLevelCounts = [Int](repeating: 0, count: maxDepth)

    var svoInternalNodes = 0
    var svoLeafNodes = 0
    var svoTotalWords = 0

    // --- Step 1: Level D-1 (2x2x2 voxel leaf cells) ---
    let leafDim = N >> 1
    var childGrid = [UInt32](repeating: emptyID, count: leafDim * leafDim * leafDim)
    var leafMaskToLocal = [UInt32](repeating: emptyID, count: 256)
    var leafMasks: [UInt8] = []
    leafMasks.reserveCapacity(255)

    for cz in 0..<leafDim {
        let bz = cz << 1
        for cy in 0..<leafDim {
            let by = cy << 1
            let rowBase = (cz * leafDim + cy) * leafDim
            for cx in 0..<leafDim {
                let bx = cx << 1
                var m: UInt8 = 0
                for oct in 0..<8 {
                    let vx = bx | (oct & 1)
                    let vy = by | ((oct >> 1) & 1)
                    let vz = bz | ((oct >> 2) & 1)
                    let bitIdx = (vz * N + vy) * N + vx
                    if ((denseBits[bitIdx >> 5] >> (bitIdx & 31)) & 1) != 0 {
                        m |= UInt8(1 << oct)
                    }
                }
                if m != 0 {
                    svoLeafNodes += 1
                    svoTotalWords += 1
                    svoLevelCounts[maxDepth - 1] += 1
                    let mi = Int(m)
                    var localId = leafMaskToLocal[mi]
                    if localId == emptyID {
                        localId = UInt32(leafMasks.count)
                        leafMasks.append(m)
                        leafMaskToLocal[mi] = localId
                    }
                    childGrid[rowBase + cx] = localId
                }
            }
        }
    }
    levelMasks[maxDepth - 1] = leafMasks

    // --- Step 2: Internal levels D-2 down to 0 (bottom-up hash deduplication) ---
    var curDim = leafDim
    for depth in stride(from: maxDepth - 2, through: 0, by: -1) {
        let parentDim = curDim >> 1
        var parentGrid = [UInt32](repeating: emptyID, count: parentDim * parentDim * parentDim)
        var dedupMap: [InternalNodeKey: UInt32] = [:]
        dedupMap.reserveCapacity(max(64, parentDim * parentDim))

        var masks: [UInt8] = []
        var children: [[UInt32]] = []

        for cz in 0..<parentDim {
            let bz = cz << 1
            for cy in 0..<parentDim {
                let by = cy << 1
                let pRow = (cz * parentDim + cy) * parentDim
                for cx in 0..<parentDim {
                    let bx = cx << 1

                    let c0 = childGrid[((bz + 0) * curDim + (by + 0)) * curDim + (bx + 0)]
                    let c1 = childGrid[((bz + 0) * curDim + (by + 0)) * curDim + (bx + 1)]
                    let c2 = childGrid[((bz + 0) * curDim + (by + 1)) * curDim + (bx + 0)]
                    let c3 = childGrid[((bz + 0) * curDim + (by + 1)) * curDim + (bx + 1)]
                    let c4 = childGrid[((bz + 1) * curDim + (by + 0)) * curDim + (bx + 0)]
                    let c5 = childGrid[((bz + 1) * curDim + (by + 0)) * curDim + (bx + 1)]
                    let c6 = childGrid[((bz + 1) * curDim + (by + 1)) * curDim + (bx + 0)]
                    let c7 = childGrid[((bz + 1) * curDim + (by + 1)) * curDim + (bx + 1)]

                    var m: UInt8 = 0
                    if c0 != emptyID { m |= 1 << 0 }
                    if c1 != emptyID { m |= 1 << 1 }
                    if c2 != emptyID { m |= 1 << 2 }
                    if c3 != emptyID { m |= 1 << 3 }
                    if c4 != emptyID { m |= 1 << 4 }
                    if c5 != emptyID { m |= 1 << 5 }
                    if c6 != emptyID { m |= 1 << 6 }
                    if c7 != emptyID { m |= 1 << 7 }

                    if m == 0 { continue }

                    svoInternalNodes += 1
                    svoTotalWords += 1 + m.nonzeroBitCount
                    svoLevelCounts[depth] += 1

                    let key = InternalNodeKey(mask: m, c0: c0, c1: c1, c2: c2, c3: c3, c4: c4, c5: c5, c6: c6, c7: c7)
                    if let existing = dedupMap[key] {
                        parentGrid[pRow + cx] = existing
                    } else {
                        let newId = UInt32(masks.count)
                        masks.append(m)
                        var packed: [UInt32] = []
                        packed.reserveCapacity(m.nonzeroBitCount)
                        if c0 != emptyID { packed.append(c0) }
                        if c1 != emptyID { packed.append(c1) }
                        if c2 != emptyID { packed.append(c2) }
                        if c3 != emptyID { packed.append(c3) }
                        if c4 != emptyID { packed.append(c4) }
                        if c5 != emptyID { packed.append(c5) }
                        if c6 != emptyID { packed.append(c6) }
                        if c7 != emptyID { packed.append(c7) }
                        children.append(packed)
                        dedupMap[key] = newId
                        parentGrid[pRow + cx] = newId
                    }
                }
            }
        }

        levelMasks[depth] = masks
        levelChildren[depth] = children
        childGrid = parentGrid
        curDim = parentDim
    }

    // --- Step 3: Level-order top-down pack into flat GPU [UInt32] pool (root at word 0) ---
    var globalOffsets = [[UInt32]](repeating: [], count: maxDepth)
    var cursor: UInt32 = 0
    for depth in 0..<maxDepth {
        let count = levelMasks[depth].count
        var offs = [UInt32](repeating: 0, count: count)
        if depth == maxDepth - 1 {
            for i in 0..<count {
                offs[i] = cursor
                cursor += 1
            }
        } else {
            for i in 0..<count {
                offs[i] = cursor
                cursor += UInt32(1 + levelChildren[depth][i].count)
            }
        }
        globalOffsets[depth] = offs
    }

    var dagWords = [UInt32]()
    dagWords.reserveCapacity(Int(cursor))
    for depth in 0..<maxDepth {
        let count = levelMasks[depth].count
        if depth == maxDepth - 1 {
            for i in 0..<count {
                dagWords.append(UInt32(levelMasks[depth][i]))
            }
        } else {
            let nextOffs = globalOffsets[depth + 1]
            for i in 0..<count {
                dagWords.append(UInt32(levelMasks[depth][i]))
                for childLocal in levelChildren[depth][i] {
                    dagWords.append(nextOffs[Int(childLocal)])
                }
            }
        }
    }

    let buildMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    // --- Step 4: Exact Bit-for-Bit Round-Trip Decompression Audit ---
    var reconBits = [UInt32](repeating: 0, count: denseBits.count)
    func decompressNode(offset: Int, depth: Int, cx: Int, cy: Int, cz: Int, halfSize: Int) {
        let m = dagWords[offset] & 0xFF
        if depth == maxDepth - 1 {
            for oct in 0..<8 {
                if ((m >> oct) & 1) != 0 {
                    let vx = cx + (oct & 1)
                    let vy = cy + ((oct >> 1) & 1)
                    let vz = cz + ((oct >> 2) & 1)
                    let idx = (vz * N + vy) * N + vx
                    reconBits[idx >> 5] |= (UInt32(1) << (idx & 31))
                }
            }
            return
        }
        var rank = 0
        for oct in 0..<8 {
            if ((m >> oct) & 1) != 0 {
                let childOff = Int(dagWords[offset + 1 + rank])
                rank += 1
                decompressNode(
                    offset: childOff,
                    depth: depth + 1,
                    cx: cx + ((oct & 1) != 0 ? halfSize : 0),
                    cy: cy + (((oct >> 1) & 1) != 0 ? halfSize : 0),
                    cz: cz + (((oct >> 2) & 1) != 0 ? halfSize : 0),
                    halfSize: halfSize >> 1
                )
            }
        }
    }
    if !dagWords.isEmpty {
        decompressNode(offset: 0, depth: 0, cx: 0, cy: 0, cz: 0, halfSize: N >> 1)
    }

    var mismatches = 0
    for i in 0..<denseBits.count {
        let diff = denseBits[i] ^ reconBits[i]
        if diff != 0 { mismatches += diff.nonzeroBitCount }
    }

    var dagInternal = 0
    var stats: [LevelStats] = []
    for d in 0..<maxDepth {
        let uCnt = levelMasks[d].count
        if d < maxDepth - 1 { dagInternal += uCnt }
        stats.append(LevelStats(depth: d, svoNodes: svoLevelCounts[d], dagUniqueNodes: uCnt))
    }
    let dagLeaf = levelMasks[maxDepth - 1].count

    return SVDAGBuildResult(
        sceneName: sceneName,
        gridDim: N,
        maxDepth: maxDepth,
        totalVoxels: N * N * N,
        solidVoxels: solidVoxels,
        denseBits: denseBits,
        dagWords: dagWords,
        svoTotalNodes: svoInternalNodes + svoLeafNodes,
        svoInternalNodes: svoInternalNodes,
        svoLeafNodes: svoLeafNodes,
        svoTotalWords: svoTotalWords,
        dagUniqueNodes: dagInternal + dagLeaf,
        dagUniqueInternalNodes: dagInternal,
        dagUniqueLeafNodes: dagLeaf,
        dagTotalWords: dagWords.count,
        levelStats: stats,
        sceneGenMs: sceneGenMs,
        buildMs: buildMs,
        roundTripMismatches: mismatches
    )
}

// ============================================================================
// METAL GPU RAYMARCH BENCHMARK ENGINE
// ============================================================================

struct RaymarchParityStats {
    let totalRays: Int
    let svdagHits: Int
    let denseHits: Int
    let falseHits: Int
    let falseMisses: Int
    let voxelMismatches: Int
    let normalMismatches: Int
    let nanOrInfCount: Int
    let maxAbsTErr: Double
    let meanSvdagSteps: Double
    let maxSvdagSteps: Int
    let meanDenseSteps: Double
    let maxDenseSteps: Int
}

final class MetalSVDAGRaymarcher {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let svdagPipe: MTLComputePipelineState
    let densePipe: MTLComputePipelineState

    init(device: MTLDevice, queue: MTLCommandQueue, shaderPath: String) throws {
        self.device = device
        self.queue = queue
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try device.makeLibrary(source: src, options: nil)
        guard let fnSvdag = lib.makeFunction(name: "svdag_raymarch_kernel"),
              let fnDense = lib.makeFunction(name: "dense_dda_raymarch_kernel") else {
            throw NSError(domain: "MetalSVDAG", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing compute kernels"])
        }
        self.svdagPipe = try device.makeComputePipelineState(function: fnSvdag)
        self.densePipe = try device.makeComputePipelineState(function: fnDense)
    }

    func makeCameraUniforms(width: Int, height: Int, gridDim N: Int, maxDepth: Int) -> RaymarchUniforms {
        let nf = Float(N)
        // Elevated 3/4 exterior architectural camera viewing the entire voxel volume
        let eye = SIMD3<Float>(-0.28 * nf, 0.72 * nf, -0.34 * nf)
        let target = SIMD3<Float>(0.50 * nf, 0.36 * nf, 0.50 * nf)
        let worldUp = SIMD3<Float>(0.0, 1.0, 0.0)
        let forward = simd_normalize(target - eye)
        let right = simd_normalize(simd_cross(forward, worldUp))
        let up = simd_cross(right, forward)
        let tanHalfFov = tan(Float(52.0 * Double.pi / 180.0) * 0.5)
        let aspect = Float(width) / Float(height)
        return RaymarchUniforms(
            width: UInt32(width),
            height: UInt32(height),
            gridDim: UInt32(N),
            maxDepth: UInt32(maxDepth),
            camPos: SIMD4<Float>(eye, 1.0),
            camRight: SIMD4<Float>(right * (tanHalfFov * aspect), 0.0),
            camUp: SIMD4<Float>(up * tanHalfFov, 0.0),
            camForward: SIMD4<Float>(forward, 0.0)
        )
    }

    func benchmark(
        build: SVDAGBuildResult,
        width: Int,
        height: Int,
        warmupRuns: Int,
        timedRuns: Int
    ) -> (
        svdagGpuMs: Double,
        svdagWallMs: Double,
        denseGpuMs: Double,
        denseWallMs: Double,
        parity: RaymarchParityStats,
        svdagHits: [RayHit],
        denseHits: [RayHit]
    ) {
        let rayCount = width * height
        let dagBuf = device.makeBuffer(
            bytes: build.dagWords,
            length: max(build.dagWords.count, 1) * MemoryLayout<UInt32>.stride,
            options: .storageModeShared
        )!
        let denseBuf = device.makeBuffer(
            bytes: build.denseBits,
            length: build.denseBits.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared
        )!
        let outSvdag = device.makeBuffer(length: rayCount * MemoryLayout<RayHit>.stride, options: .storageModeShared)!
        let outDense = device.makeBuffer(length: rayCount * MemoryLayout<RayHit>.stride, options: .storageModeShared)!

        var uniforms = makeCameraUniforms(width: width, height: height, gridDim: build.gridDim, maxDepth: build.maxDepth)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1)

        func dispatchOnce(pipe: MTLComputePipelineState, geomBuf: MTLBuffer, outBuf: MTLBuffer) -> (gpuMs: Double, wallMs: Double) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(pipe)
                enc.setBuffer(geomBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&uniforms, length: MemoryLayout<RaymarchUniforms>.stride, index: 2)
                enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wallMs
            return (gpuMs, wallMs)
        }

        var svdagGpu: [Double] = [], svdagWall: [Double] = []
        var denseGpu: [Double] = [], denseWall: [Double] = []

        for r in 0..<(warmupRuns + timedRuns) {
            let s = dispatchOnce(pipe: svdagPipe, geomBuf: dagBuf, outBuf: outSvdag)
            let d = dispatchOnce(pipe: densePipe, geomBuf: denseBuf, outBuf: outDense)
            if r >= warmupRuns {
                svdagGpu.append(s.gpuMs); svdagWall.append(s.wallMs)
                denseGpu.append(d.gpuMs); denseWall.append(d.wallMs)
            }
        }
        svdagGpu.sort(); svdagWall.sort()
        denseGpu.sort(); denseWall.sort()

        let sPtr = outSvdag.contents().bindMemory(to: RayHit.self, capacity: rayCount)
        let dPtr = outDense.contents().bindMemory(to: RayHit.self, capacity: rayCount)
        let sHits = Array(UnsafeBufferPointer(start: sPtr, count: rayCount))
        let dHits = Array(UnsafeBufferPointer(start: dPtr, count: rayCount))

        var svdagHitCnt = 0, denseHitCnt = 0
        var falseHits = 0, falseMisses = 0
        var voxelMismatches = 0, normalMismatches = 0, nanInf = 0
        var maxTErr = 0.0
        var sumSSteps: UInt64 = 0, maxSSteps = 0
        var sumDSteps: UInt64 = 0, maxDSteps = 0

        for i in 0..<rayCount {
            let a = sHits[i]
            let b = dHits[i]
            if a.tHit.isNaN || a.tHit.isInfinite || b.tHit.isNaN || b.tHit.isInfinite {
                nanInf += 1
            }
            let aHit = (a.packedVoxel & 0x80000000) != 0
            let bHit = (b.packedVoxel & 0x80000000) != 0
            if aHit { svdagHitCnt += 1 }
            if bHit { denseHitCnt += 1 }

            if aHit && !bHit { falseHits += 1 }
            else if !aHit && bHit { falseMisses += 1 }
            else if aHit && bHit {
                if a.packedVoxel != b.packedVoxel { voxelMismatches += 1 }
                if a.packedNormal != b.packedNormal { normalMismatches += 1 }
                maxTErr = max(maxTErr, abs(Double(a.tHit) - Double(b.tHit)))
            }

            sumSSteps += UInt64(a.steps)
            maxSSteps = max(maxSSteps, Int(a.steps))
            sumDSteps += UInt64(b.steps)
            maxDSteps = max(maxDSteps, Int(b.steps))
        }

        let parity = RaymarchParityStats(
            totalRays: rayCount,
            svdagHits: svdagHitCnt,
            denseHits: denseHitCnt,
            falseHits: falseHits,
            falseMisses: falseMisses,
            voxelMismatches: voxelMismatches,
            normalMismatches: normalMismatches,
            nanOrInfCount: nanInf,
            maxAbsTErr: maxTErr,
            meanSvdagSteps: Double(sumSSteps) / Double(rayCount),
            maxSvdagSteps: maxSSteps,
            meanDenseSteps: Double(sumDSteps) / Double(rayCount),
            maxDenseSteps: maxDSteps
        )

        return (
            svdagGpu[svdagGpu.count / 2],
            svdagWall[svdagWall.count / 2],
            denseGpu[denseGpu.count / 2],
            denseWall[denseWall.count / 2],
            parity,
            sHits,
            dHits
        )
    }
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let cwd = FileManager.default.currentDirectoryPath
let shaderPath = "\(cwd)/shaders/svdag_dda.metal"

do {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fputs("ERROR: No Metal GPU device available.\n", stderr)
        exit(1)
    }

    var outBenchPath = "\(cwd)/benchmarks.json"
    var exportVerifyDir: String? = nil
    var i = 1
    while i < args.count {
        if args[i] == "--out", i + 1 < args.count {
            outBenchPath = args[i + 1]; i += 2
        } else if args[i] == "--export-verify", i + 1 < args.count {
            exportVerifyDir = args[i + 1]; i += 2
        } else if args[i] == "--benchmark" {
            i += 1
        } else if args[i] == "--help" || args[i] == "-h" {
            print("Usage: ./metal-svdag-raymarch [--benchmark] [--out benchmarks.json] [--export-verify <dir>]")
            exit(0)
        } else {
            fputs("Unknown argument: \(args[i])\n", stderr)
            exit(2)
        }
    }

    let raymarcher = try MetalSVDAGRaymarcher(device: device, queue: queue, shaderPath: shaderPath)
    let width = 512
    let height = 512
    let warmupRuns = 5
    let timedRuns = 30

    let configs: [(scene: String, dim: Int)] = [
        ("colonnade", 64),
        ("colonnade", 128),
        ("colonnade", 256),
        ("menger", 64),
        ("menger", 128),
        ("menger", 256)
    ]

    print("metal-svdag-raymarch | GPU: \(device.name) | \(width)x\(height) (\(width * height) primary rays, median of \(timedRuns) runs)")

    var resultsList: [[String: Any]] = []

    if let vDir = exportVerifyDir {
        try FileManager.default.createDirectory(atPath: vDir, withIntermediateDirectories: true)
    }

    for cfg in configs {
        let gen = generateDenseScene(scene: cfg.scene, gridDim: cfg.dim)
        let build = buildSVDAG(
            sceneName: cfg.scene,
            gridDim: cfg.dim,
            denseBits: gen.bits,
            solidVoxels: gen.solidCount,
            sceneGenMs: gen.genMs
        )
        let run = raymarcher.benchmark(
            build: build,
            width: width,
            height: height,
            warmupRuns: warmupRuns,
            timedRuns: timedRuns
        )

        let denseBitBytes = build.totalVoxels / 8
        let denseByteBytes = build.totalVoxels
        let svoBytes = build.svoTotalWords * 4
        let dagBytes = build.dagTotalWords * 4

        let compDagVsDenseBit = Double(denseBitBytes) / Double(max(dagBytes, 1))
        let compDagVsDenseByte = Double(denseByteBytes) / Double(max(dagBytes, 1))
        let compSvoVsDenseBit = Double(denseBitBytes) / Double(max(svoBytes, 1))
        let compDagVsSvoBytes = Double(svoBytes) / Double(max(dagBytes, 1))
        let compDagVsSvoNodes = Double(build.svoTotalNodes) / Double(max(build.dagUniqueNodes, 1))

        let speedupGpu = run.denseGpuMs / max(run.svdagGpuMs, 1e-6)
        let stepReduction = run.parity.meanDenseSteps / max(run.parity.meanSvdagSteps, 1e-6)
        let svdagMrays = (Double(width * height) / 1e6) / (run.svdagGpuMs / 1000.0)
        let denseMrays = (Double(width * height) / 1e6) / (run.denseGpuMs / 1000.0)

        let scenePad = cfg.scene.padding(toLength: 9, withPad: " ", startingAt: 0)
        print("  \(scenePad) " + String(
            format: "%3d^3 | BitGrid %7d B -> SVO %7d B (%6d nodes) -> SVDAG %6d B (%5d nodes, %.2fx vs bitgrid, %.2fx vs SVO) | GPU %.3f ms vs %.3f ms (%.2fx) | steps %.1f vs %.1f (%.2fx) | err(H/M/V/N)=%d/%d/%d/%d tErr=%.1e",
            cfg.dim,
            denseBitBytes, svoBytes, build.svoTotalNodes, dagBytes, build.dagUniqueNodes,
            compDagVsDenseBit, compDagVsSvoBytes,
            run.svdagGpuMs, run.denseGpuMs, speedupGpu,
            run.parity.meanSvdagSteps, run.parity.meanDenseSteps, stepReduction,
            run.parity.falseHits, run.parity.falseMisses, run.parity.voxelMismatches, run.parity.normalMismatches,
            run.parity.maxAbsTErr
        ))

        let levelBreakdown: [[String: Any]] = build.levelStats.map { st in
            [
                "depth": st.depth,
                "svo_nodes": st.svoNodes,
                "dag_unique_nodes": st.dagUniqueNodes,
                "dedup_ratio": round4(Double(st.svoNodes) / Double(max(st.dagUniqueNodes, 1)))
            ]
        }

        let entry: [String: Any] = [
            "scene": cfg.scene,
            "grid_dim": cfg.dim,
            "max_depth": build.maxDepth,
            "total_voxels": build.totalVoxels,
            "solid_voxels": build.solidVoxels,
            "fill_ratio_pct": round4(Double(build.solidVoxels) * 100.0 / Double(build.totalVoxels)),
            "compression": [
                "dense_1bit_bytes": denseBitBytes,
                "dense_1byte_bytes": denseByteBytes,
                "svo_total_nodes": build.svoTotalNodes,
                "svo_internal_nodes": build.svoInternalNodes,
                "svo_leaf_nodes": build.svoLeafNodes,
                "svo_bytes": svoBytes,
                "svdag_unique_nodes": build.dagUniqueNodes,
                "svdag_unique_internal_nodes": build.dagUniqueInternalNodes,
                "svdag_unique_leaf_nodes": build.dagUniqueLeafNodes,
                "svdag_total_words": build.dagTotalWords,
                "svdag_bytes": dagBytes,
                "svo_vs_dense_1bit_ratio": round4(compSvoVsDenseBit),
                "svdag_vs_dense_1bit_ratio": round4(compDagVsDenseBit),
                "svdag_vs_dense_1byte_ratio": round4(compDagVsDenseByte),
                "svdag_vs_svo_byte_ratio": round4(compDagVsSvoBytes),
                "svdag_vs_svo_node_ratio": round4(compDagVsSvoNodes),
                "round_trip_decompression_mismatches": build.roundTripMismatches,
                "level_breakdown": levelBreakdown
            ],
            "cpu_build": [
                "scene_gen_ms": round4(build.sceneGenMs),
                "svdag_build_ms": round4(build.buildMs)
            ],
            "gpu_raymarch": [
                "svdag_median_gpu_ms": round4(run.svdagGpuMs),
                "svdag_median_wall_ms": round4(run.svdagWallMs),
                "svdag_mrays_per_sec": round2(svdagMrays),
                "dense_median_gpu_ms": round4(run.denseGpuMs),
                "dense_median_wall_ms": round4(run.denseWallMs),
                "dense_mrays_per_sec": round2(denseMrays),
                "gpu_speedup_svdag_vs_dense": round4(speedupGpu),
                "mean_svdag_steps_per_ray": round4(run.parity.meanSvdagSteps),
                "max_svdag_steps": run.parity.maxSvdagSteps,
                "mean_dense_steps_per_ray": round4(run.parity.meanDenseSteps),
                "max_dense_steps": run.parity.maxDenseSteps,
                "mean_step_reduction_ratio": round4(stepReduction)
            ],
            "parity": [
                "total_rays": run.parity.totalRays,
                "svdag_hits": run.parity.svdagHits,
                "dense_hits": run.parity.denseHits,
                "false_hits": run.parity.falseHits,
                "false_misses": run.parity.falseMisses,
                "voxel_coord_mismatches": run.parity.voxelMismatches,
                "normal_mismatches": run.parity.normalMismatches,
                "nan_or_inf_count": run.parity.nanOrInfCount,
                "max_abs_t_error": run.parity.maxAbsTErr
            ]
        ]
        resultsList.append(entry)

        // Export raw verification artifacts for independent Python audit on key cases
        if let vDir = exportVerifyDir, (cfg.dim == 64 || cfg.dim == 128 || (cfg.scene == "colonnade" && cfg.dim == 256)) {
            let prefix = "\(vDir)/\(cfg.scene)_\(cfg.dim)"
            var dagData = Data()
            build.dagWords.withUnsafeBytes { dagData.append(contentsOf: $0) }
            try dagData.write(to: URL(fileURLWithPath: "\(prefix)_dag.bin"))

            var bitsData = Data()
            build.denseBits.withUnsafeBytes { bitsData.append(contentsOf: $0) }
            try bitsData.write(to: URL(fileURLWithPath: "\(prefix)_dense.bin"))

            var sHitData = Data()
            run.svdagHits.withUnsafeBytes { sHitData.append(contentsOf: $0) }
            try sHitData.write(to: URL(fileURLWithPath: "\(prefix)_svdag_hits.bin"))

            var dHitData = Data()
            run.denseHits.withUnsafeBytes { dHitData.append(contentsOf: $0) }
            try dHitData.write(to: URL(fileURLWithPath: "\(prefix)_dense_hits.bin"))
        }
    }

    let df = DateFormatter()
    df.locale = Locale(identifier: "en_US_POSIX")
    df.timeZone = TimeZone(secondsFromGMT: 0)
    df.dateFormat = "yyyy-MM-dd'T'HH:mm:ss'Z'"

    let report: [String: Any] = [
        "benchmark_date_utc": df.string(from: Date()),
        "hardware": [
            "gpu_name": device.name,
            "is_low_power": device.isLowPower,
            "has_unified_memory": device.hasUnifiedMemory,
            "max_threads_per_threadgroup": device.maxThreadsPerThreadgroup.width
        ],
        "configuration": [
            "ray_resolution": [width, height],
            "total_rays_per_dispatch": width * height,
            "warmup_runs": warmupRuns,
            "timed_runs": timedRuns,
            "scenes": ["colonnade", "menger"],
            "resolutions": [64, 128, 256]
        ],
        "benchmarks": resultsList
    ]

    let jsonData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: URL(fileURLWithPath: outBenchPath))
    print("Wrote \(outBenchPath)")
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
