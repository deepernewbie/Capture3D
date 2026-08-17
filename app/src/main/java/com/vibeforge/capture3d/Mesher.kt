package com.vibeforge.capture3d

import kotlin.math.floor
import kotlin.math.sqrt

/** An indexed triangle mesh with per-vertex normals and colours. */
class Mesh(
    val positions: FloatArray,
    val normals: FloatArray,
    val colors: FloatArray,
    val indices: IntArray,
    val vertexCount: Int,
    val triangleCount: Int,
    val cellSize: Float
)

/**
 * Turns a point cloud into a watertight-ish surface.
 *
 * The field is binary occupancy, blurred a few times, with the surface taken at a
 * fixed iso level. Using occupancy rather than raw point density makes the result
 * independent of how long the user lingered in one spot, and the blur does three
 * useful jobs at once: it smooths the surface, closes small sampling gaps, and
 * deletes isolated points, whose blurred value falls far below the iso level.
 *
 * Polygonisation is marching tetrahedra rather than marching cubes. The cases are
 * derived from which corners are inside instead of read from a 256-entry table,
 * which removes a whole class of transcription bugs, and it cannot produce the
 * ambiguous-face holes that plain marching cubes does.
 */
object Mesher {

    private const val MAX_CELLS = 4_000_000
    private const val MAX_SIGNED_CELLS = 3_000_000

    /** The six tetrahedra of a cube, all sharing the 0-6 diagonal. */
    private val TETS = arrayOf(
        intArrayOf(0, 5, 1, 6),
        intArrayOf(0, 1, 2, 6),
        intArrayOf(0, 2, 3, 6),
        intArrayOf(0, 3, 7, 6),
        intArrayOf(0, 7, 4, 6),
        intArrayOf(0, 4, 5, 6)
    )

    // Cube corner offsets, matching the tetrahedra above.
    private val CX = intArrayOf(0, 1, 1, 0, 0, 1, 1, 0)
    private val CY = intArrayOf(0, 0, 1, 1, 0, 0, 1, 1)
    private val CZ = intArrayOf(0, 0, 0, 0, 1, 1, 1, 1)

    /**
     * Signed distance reconstruction, used whenever the cloud carries oriented normals.
     *
     * Each point writes its signed distance along its own normal into the cells around
     * it, weighted by proximity. The zero crossing of the accumulated field is the
     * surface. Unlike an occupancy field, this places vertices at a true sub-voxel
     * position: a wall halfway between two grid planes comes out halfway, instead of
     * snapping to whichever plane happened to be occupied.
     *
     * Cubes with any unobserved corner are skipped, so unscanned space stays open
     * rather than being closed off with invented geometry.
     */
    fun buildSigned(
        points: PointData,
        normals: FloatArray,
        requestedCell: Float,
        smoothIterations: Int,
        log: (String) -> Unit
    ): Mesh? {
        if (points.count < 100) {
            log("Not enough points to build a surface")
            return null
        }
        var cell = requestedCell
        val margin = 4
        var nx: Int
        var ny: Int
        var nz: Int
        var originX: Float
        var originY: Float
        var originZ: Float
        while (true) {
            originX = points.lowX - margin * cell
            originY = points.lowY - margin * cell
            originZ = points.lowZ - margin * cell
            nx = ((points.highX - points.lowX) / cell).toInt() + margin * 2
            ny = ((points.highY - points.lowY) / cell).toInt() + margin * 2
            nz = ((points.highZ - points.lowZ) / cell).toInt() + margin * 2
            if (nx < 4) nx = 4
            if (ny < 4) ny = 4
            if (nz < 4) nz = 4
            if (nx.toLong() * ny.toLong() * nz.toLong() <= MAX_SIGNED_CELLS) break
            cell *= 1.25f
        }
        val total = nx * ny * nz
        log("Signed grid " + nx + "x" + ny + "x" + nz + " at " + String.format("%.0f", cell * 100) + " mm")

        val sdf = FloatArray(total)
        val weight = FloatArray(total)
        val truncation = cell * 2.2f
        val support = cell * 1.8f
        val span = 2

        var i = 0
        var reported = 0
        while (i < points.count) {
            val o = i * 6
            val px = points.data[o]
            val py = points.data[o + 1]
            val pz = points.data[o + 2]
            val nxv = normals[i * 3]
            val nyv = normals[i * 3 + 1]
            val nzv = normals[i * 3 + 2]

            val gx = ((px - originX) / cell).toInt()
            val gy = ((py - originY) / cell).toInt()
            val gz = ((pz - originZ) / cell).toInt()

            var dz = -span
            while (dz <= span) {
                val cz = gz + dz
                if (cz in 0 until nz) {
                    val wz = originZ + cz * cell
                    var dy = -span
                    while (dy <= span) {
                        val cy = gy + dy
                        if (cy in 0 until ny) {
                            val wy = originY + cy * cell
                            var dx = -span
                            while (dx <= span) {
                                val cx = gx + dx
                                if (cx in 0 until nx) {
                                    val wx = originX + cx * cell
                                    val ex = wx - px
                                    val ey = wy - py
                                    val ez = wz - pz
                                    val dist2 = ex * ex + ey * ey + ez * ez
                                    if (dist2 <= support * support) {
                                        val signed = ex * nxv + ey * nyv + ez * nzv
                                        if (signed > -truncation && signed < truncation) {
                                            val d = sqrt(dist2)
                                            val w = 1f - d / support
                                            val at = (cz * ny + cy) * nx + cx
                                            sdf[at] += signed * w
                                            weight[at] += w
                                        }
                                    }
                                }
                                dx++
                            }
                        }
                        dy++
                    }
                }
                dz++
            }
            i++
            if (i - reported > 150000) {
                reported = i
                log("Fused " + i + " of " + points.count + " points")
            }
        }

        var observed = 0
        var k = 0
        while (k < total) {
            val w = weight[k]
            if (w > 1e-6f) {
                sdf[k] /= w
                observed++
            } else {
                sdf[k] = Float.NaN
            }
            k++
        }
        log("Observed cells: " + observed)
        if (observed < 50) {
            log("Too little observed volume to mesh")
            return null
        }

        val colors = ColorGrid(points, cell, originX, originY, originZ)
        var mesh = polygoniseSigned(sdf, nx, ny, nz, cell, originX, originY, originZ, colors)
        if (mesh == null) {
            log("No zero crossing found")
            return null
        }
        if (smoothIterations > 0) {
            log("Smoothing " + mesh.vertexCount + " vertices")
            mesh = Smoothing.taubin(mesh, smoothIterations)
        }
        log("Surface complete")
        return mesh
    }

    private fun polygoniseSigned(
        field: FloatArray, nx: Int, ny: Int, nz: Int, cell: Float,
        originX: Float, originY: Float, originZ: Float, colors: ColorGrid
    ): Mesh? {
        val verts = GrowableFloats(1 shl 16)
        val norms = GrowableFloats(1 shl 16)
        val cols = GrowableFloats(1 shl 16)
        val tris = GrowableInts(1 shl 16)
        val edgeCache = LongIntMap(1 shl 16)

        val cornerIndex = IntArray(8)
        val cornerValue = FloatArray(8)
        val inside = IntArray(4)
        val outside = IntArray(4)
        val ring = IntArray(4)

        for (z in 0 until nz - 1) {
            for (y in 0 until ny - 1) {
                for (x in 0 until nx - 1) {
                    var allIn = true
                    var allOut = true
                    var known = true
                    for (c in 0 until 8) {
                        val at = ((z + CZ[c]) * ny + (y + CY[c])) * nx + (x + CX[c])
                        cornerIndex[c] = at
                        val v = field[at]
                        if (v.isNaN()) {
                            known = false
                            break
                        }
                        cornerValue[c] = v
                        // Negative is inside the surface, following the normal outward.
                        if (v < 0f) allOut = false else allIn = false
                    }
                    if (!known || allIn || allOut) continue

                    for (t in TETS) {
                        var inCount = 0
                        var outCount = 0
                        for (m in 0 until 4) {
                            val c = t[m]
                            if (cornerValue[c] < 0f) inside[inCount++] = c else outside[outCount++] = c
                        }
                        when (inCount) {
                            0, 4 -> {}
                            1 -> {
                                val a = signedVertex(inside[0], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                val b = signedVertex(inside[0], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                val c2 = signedVertex(inside[0], outside[2], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                tris.add(a); tris.add(b); tris.add(c2)
                            }
                            3 -> {
                                val a = signedVertex(outside[0], inside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                val b = signedVertex(outside[0], inside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                val c2 = signedVertex(outside[0], inside[2], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                tris.add(a); tris.add(b); tris.add(c2)
                            }
                            else -> {
                                ring[0] = signedVertex(inside[0], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                ring[1] = signedVertex(inside[0], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                ring[2] = signedVertex(inside[1], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                ring[3] = signedVertex(inside[1], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, verts, norms, cols, edgeCache, colors)
                                tris.add(ring[0]); tris.add(ring[1]); tris.add(ring[2])
                                tris.add(ring[0]); tris.add(ring[2]); tris.add(ring[3])
                            }
                        }
                    }
                }
            }
        }
        val vertexCount = verts.size / 3
        val triangleCount = tris.size / 3
        if (vertexCount == 0 || triangleCount == 0) return null
        return Mesh(
            verts.trimmed(), norms.trimmed(), cols.trimmed(), tris.trimmedInts(),
            vertexCount, triangleCount, cell
        )
    }

    private fun signedVertex(
        ca: Int, cb: Int, cornerIndex: IntArray, cornerValue: FloatArray,
        field: FloatArray, nx: Int, ny: Int, nz: Int, cell: Float,
        originX: Float, originY: Float, originZ: Float,
        verts: GrowableFloats, norms: GrowableFloats, cols: GrowableFloats,
        cache: LongIntMap, colors: ColorGrid
    ): Int {
        val ia = cornerIndex[ca]
        val ib = cornerIndex[cb]
        val lo = if (ia < ib) ia else ib
        val hi = if (ia < ib) ib else ia
        val key = lo.toLong() * 4_500_000L + hi.toLong()
        val cached = cache.get(key)
        if (cached >= 0) return cached

        val va = cornerValue[ca]
        val vb = cornerValue[cb]
        // The zero crossing, which is where the sub-voxel accuracy comes from.
        var t = if (vb != va) (0f - va) / (vb - va) else 0.5f
        if (t < 0f) t = 0f
        if (t > 1f) t = 1f

        val ax = ia % nx
        val ay = (ia / nx) % ny
        val az = ia / (nx * ny)
        val bx = ib % nx
        val by = (ib / nx) % ny
        val bz = ib / (nx * ny)

        val px = originX + (ax + (bx - ax) * t) * cell
        val py = originY + (ay + (by - ay) * t) * cell
        val pz = originZ + (az + (bz - az) * t) * cell

        val n = FloatArray(3)
        val n2 = FloatArray(3)
        gradientSafe(field, nx, ny, nz, ax, ay, az, n)
        gradientSafe(field, nx, ny, nz, bx, by, bz, n2)
        var gx = n[0] + (n2[0] - n[0]) * t
        var gy = n[1] + (n2[1] - n[1]) * t
        var gz = n[2] + (n2[2] - n[2]) * t
        val len = sqrt(gx * gx + gy * gy + gz * gz)
        if (len > 1e-6f) {
            // Distance rises outward, so the gradient already points out.
            gx /= len; gy /= len; gz /= len
        } else {
            gx = 0f; gy = 1f; gz = 0f
        }

        val index = verts.size / 3
        verts.add(px); verts.add(py); verts.add(pz)
        norms.add(gx); norms.add(gy); norms.add(gz)
        colors.sample(px, py, pz, cols)
        cache.put(key, index)
        return index
    }

    /** Central difference that ignores unobserved neighbours. */
    private fun gradientSafe(field: FloatArray, nx: Int, ny: Int, nz: Int, x: Int, y: Int, z: Int, out: FloatArray) {
        out[0] = axisDelta(field, nx, ny, nz, x, y, z, 1, 0, 0)
        out[1] = axisDelta(field, nx, ny, nz, x, y, z, 0, 1, 0)
        out[2] = axisDelta(field, nx, ny, nz, x, y, z, 0, 0, 1)
    }

    private fun axisDelta(
        field: FloatArray, nx: Int, ny: Int, nz: Int,
        x: Int, y: Int, z: Int, dx: Int, dy: Int, dz: Int
    ): Float {
        val cx = x + dx; val cy = y + dy; val cz = z + dz
        val mx = x - dx; val my = y - dy; val mz = z - dz
        val here = field[(z * ny + y) * nx + x]
        var plus = here
        var minus = here
        if (cx in 0 until nx && cy in 0 until ny && cz in 0 until nz) {
            val v = field[(cz * ny + cy) * nx + cx]
            if (!v.isNaN()) plus = v
        }
        if (mx in 0 until nx && my in 0 until ny && mz in 0 until nz) {
            val v = field[(mz * ny + my) * nx + mx]
            if (!v.isNaN()) minus = v
        }
        return plus - minus
    }

    /**
     * Meshes the signed distance field at its zero crossing. Unlike the occupancy
     * route below, the SDF localises the surface inside each voxel from the averaged
     * depth measurements themselves, so the mesh sits on the wall rather than on a
     * blurred shell around it. Cells with any unobserved corner are skipped, which
     * leaves honest holes where nothing was seen instead of inventing closure.
     */
    fun buildFromSdf(
        map: VoxelMap,
        points: PointData,
        requestedCell: Float,
        log: (String) -> Unit
    ): Mesh? {
        // The grid must BE the voxel lattice: cells the same size and the origin
        // snapped so every sample point is a voxel centre. Any offset between the two
        // lattices reintroduces the half voxel error the centre referencing removed.
        var cell = map.voxelSize
        while (cell < requestedCell * 0.99f) cell *= 2f
        val margin = 2
        var nx: Int; var ny: Int; var nz: Int
        var originX: Float; var originY: Float; var originZ: Float
        while (true) {
            originX = (Math.floor(((points.lowX - margin * cell) / map.voxelSize).toDouble()) * map.voxelSize).toFloat()
            originY = (Math.floor(((points.lowY - margin * cell) / map.voxelSize).toDouble()) * map.voxelSize).toFloat()
            originZ = (Math.floor(((points.lowZ - margin * cell) / map.voxelSize).toDouble()) * map.voxelSize).toFloat()
            nx = ((points.highX - points.lowX) / cell).toInt() + margin * 2
            ny = ((points.highY - points.lowY) / cell).toInt() + margin * 2
            nz = ((points.highZ - points.lowZ) / cell).toInt() + margin * 2
            if (nx < 4) nx = 4
            if (ny < 4) ny = 4
            if (nz < 4) nz = 4
            if (nx.toLong() * ny * nz <= MAX_CELLS) break
            cell *= 1.25f
        }
        val total = nx * ny * nz
        log("SDF grid " + nx + "x" + ny + "x" + nz + " at " + String.format("%.0f", cell * 100) + " mm")

        // Sample the sparse map onto the dense grid. Unknown stays NaN and the
        // polygoniser refuses any cube that touches one.
        val field = FloatArray(total)
        var known = 0
        var idx = 0
        for (z in 0 until nz) {
            val wz = originZ + (z + 0.5f) * cell
            for (y in 0 until ny) {
                val wy = originY + (y + 0.5f) * cell
                var x = 0
                val rowBase = (z * ny + y) * nx
                while (x < nx) {
                    val v = map.sdfAt(originX + (x + 0.5f) * cell, wy, wz)
                    field[rowBase + x] = v
                    if (!v.isNaN()) known++
                    x++
                }
                idx += nx
            }
        }
        log("Observed cells: " + known)
        if (known < 100) {
            log("Too little signed distance data; falling back to occupancy")
            return null
        }
        val colors = ColorGrid(points, cell, originX, originY, originZ)
        val out = polygonise(field, nx, ny, nz, cell, originX, originY, originZ, 0f, colors, nanIsUnknown = true)
        if (out == null) log("No zero crossing found")
        return out
    }

    fun build(
        points: PointData,
        requestedCell: Float,
        smoothPasses: Int,
        iso: Float,
        log: (String) -> Unit
    ): Mesh? {
        if (points.count < 100) {
            log("Not enough points to build a surface")
            return null
        }

        // Frame the grid on the reliable bounds so a few stray points cannot
        // explode the grid size.
        var cell = requestedCell
        val margin = 4
        var nx = 0
        var ny = 0
        var nz = 0
        var originX = 0f
        var originY = 0f
        var originZ = 0f
        while (true) {
            originX = points.lowX - margin * cell
            originY = points.lowY - margin * cell
            originZ = points.lowZ - margin * cell
            nx = ((points.highX - points.lowX) / cell).toInt() + margin * 2
            ny = ((points.highY - points.lowY) / cell).toInt() + margin * 2
            nz = ((points.highZ - points.lowZ) / cell).toInt() + margin * 2
            if (nx < 4) nx = 4
            if (ny < 4) ny = 4
            if (nz < 4) nz = 4
            val total = nx.toLong() * ny.toLong() * nz.toLong()
            if (total <= MAX_CELLS) break
            cell *= 1.25f
        }
        val total = nx * ny * nz
        log("Grid " + nx + "x" + ny + "x" + nz + " at " + String.format("%.0f", cell * 100) + " mm")

        val field = FloatArray(total)

        // Occupancy, not density: a cell either holds surface or it does not.
        var i = 0
        var used = 0
        while (i < points.count) {
            val o = i * 6
            val gx = ((points.data[o] - originX) / cell).toInt()
            val gy = ((points.data[o + 1] - originY) / cell).toInt()
            val gz = ((points.data[o + 2] - originZ) / cell).toInt()
            if (gx in 0 until nx && gy in 0 until ny && gz in 0 until nz) {
                val at = (gz * ny + gy) * nx + gx
                if (field[at] == 0f) used++
                field[at] = 1f
            }
            i++
        }
        log("Occupied cells: " + used)
        if (used < 50) {
            log("Too little occupied volume to mesh")
            return null
        }

        val temp = FloatArray(total)
        for (pass in 0 until smoothPasses.coerceAtLeast(1)) {
            blur(field, temp, nx, ny, nz)
        }

        val colors = ColorGrid(points, cell, originX, originY, originZ)
        val out = polygonise(field, nx, ny, nz, cell, originX, originY, originZ, iso, colors)
        if (out == null) log("No surface found at this setting")
        return out
    }

    /** Separable 1-2-1 blur, run once along each axis. */
    private fun blur(field: FloatArray, temp: FloatArray, nx: Int, ny: Int, nz: Int) {
        // X
        for (z in 0 until nz) {
            for (y in 0 until ny) {
                val row = (z * ny + y) * nx
                for (x in 0 until nx) {
                    val c = field[row + x]
                    val l = if (x > 0) field[row + x - 1] else c
                    val r = if (x < nx - 1) field[row + x + 1] else c
                    temp[row + x] = (l + 2f * c + r) * 0.25f
                }
            }
        }
        // Y
        for (z in 0 until nz) {
            for (y in 0 until ny) {
                val row = (z * ny + y) * nx
                val up = (z * ny + (y - 1)) * nx
                val dn = (z * ny + (y + 1)) * nx
                for (x in 0 until nx) {
                    val c = temp[row + x]
                    val l = if (y > 0) temp[up + x] else c
                    val r = if (y < ny - 1) temp[dn + x] else c
                    field[row + x] = (l + 2f * c + r) * 0.25f
                }
            }
        }
        // Z
        val plane = nx * ny
        for (z in 0 until nz) {
            for (y in 0 until ny) {
                val row = (z * ny + y) * nx
                for (x in 0 until nx) {
                    val at = row + x
                    val c = field[at]
                    val l = if (z > 0) field[at - plane] else c
                    val r = if (z < nz - 1) field[at + plane] else c
                    temp[at] = (l + 2f * c + r) * 0.25f
                }
            }
        }
        System.arraycopy(temp, 0, field, 0, field.size)
    }

    private fun polygonise(
        field: FloatArray, nx: Int, ny: Int, nz: Int, cell: Float,
        originX: Float, originY: Float, originZ: Float, iso: Float, colors: ColorGrid,
        nanIsUnknown: Boolean = false
    ): Mesh? {
        val verts = GrowableFloats(1 shl 16)
        val norms = GrowableFloats(1 shl 16)
        val cols = GrowableFloats(1 shl 16)
        val tris = GrowableInts(1 shl 16)
        val edgeCache = LongIntMap(1 shl 16)

        val cornerIndex = IntArray(8)
        val cornerValue = FloatArray(8)
        val inside = IntArray(4)
        val outside = IntArray(4)
        val ring = IntArray(4)

        for (z in 0 until nz - 1) {
            for (y in 0 until ny - 1) {
                for (x in 0 until nx - 1) {
                    var allIn = true
                    var allOut = true
                    var unknown = false
                    for (c in 0 until 8) {
                        val gx = x + CX[c]
                        val gy = y + CY[c]
                        val gz = z + CZ[c]
                        val at = (gz * ny + gy) * nx + gx
                        cornerIndex[c] = at
                        val v = field[at]
                        if (nanIsUnknown && v.isNaN()) {
                            unknown = true
                            break
                        }
                        cornerValue[c] = v
                        if (v >= iso) allOut = false else allIn = false
                    }
                    if (unknown || allIn || allOut) continue

                    for (t in TETS) {
                        var inCount = 0
                        var outCount = 0
                        for (k in 0 until 4) {
                            val c = t[k]
                            if (cornerValue[c] >= iso) {
                                inside[inCount++] = c
                            } else {
                                outside[outCount++] = c
                            }
                        }
                        when (inCount) {
                            0, 4 -> {}
                            1 -> {
                                val a = vertexOn(inside[0], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                val b = vertexOn(inside[0], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                val c2 = vertexOn(inside[0], outside[2], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                tris.add(a); tris.add(b); tris.add(c2)
                            }
                            3 -> {
                                val a = vertexOn(outside[0], inside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                val b = vertexOn(outside[0], inside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                val c2 = vertexOn(outside[0], inside[2], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                tris.add(a); tris.add(b); tris.add(c2)
                            }
                            else -> {
                                // Two in, two out: the crossing is a quad. Walking it as
                                // in0-out0, in0-out1, in1-out1, in1-out0 keeps the ring
                                // in order, so splitting it never self-intersects.
                                ring[0] = vertexOn(inside[0], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                ring[1] = vertexOn(inside[0], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                ring[2] = vertexOn(inside[1], outside[1], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                ring[3] = vertexOn(inside[1], outside[0], cornerIndex, cornerValue, field, nx, ny, nz, cell, originX, originY, originZ, iso, verts, norms, cols, edgeCache, colors)
                                tris.add(ring[0]); tris.add(ring[1]); tris.add(ring[2])
                                tris.add(ring[0]); tris.add(ring[2]); tris.add(ring[3])
                            }
                        }
                    }
                }
            }
        }

        val vertexCount = verts.size / 3
        val triangleCount = tris.size / 3
        if (vertexCount == 0 || triangleCount == 0) return null
        return Mesh(
            verts.trimmed(), norms.trimmed(), cols.trimmed(), tris.trimmedInts(),
            vertexCount, triangleCount, cell
        )
    }

    /** Interpolates a vertex on the edge between two grid corners, reusing shared edges. */
    private fun vertexOn(
        ca: Int, cb: Int, cornerIndex: IntArray, cornerValue: FloatArray,
        field: FloatArray, nx: Int, ny: Int, nz: Int, cell: Float,
        originX: Float, originY: Float, originZ: Float, iso: Float,
        verts: GrowableFloats, norms: GrowableFloats, cols: GrowableFloats,
        cache: LongIntMap, colors: ColorGrid
    ): Int {
        val ia = cornerIndex[ca]
        val ib = cornerIndex[cb]
        val lo = if (ia < ib) ia else ib
        val hi = if (ia < ib) ib else ia
        val key = lo.toLong() * 4_500_000L + hi.toLong()
        val cached = cache.get(key)
        if (cached >= 0) return cached

        val va = cornerValue[ca]
        val vb = cornerValue[cb]
        var t = if (vb != va) (iso - va) / (vb - va) else 0.5f
        if (t < 0f) t = 0f
        if (t > 1f) t = 1f

        val ax = ia % nx
        val ay = (ia / nx) % ny
        val az = ia / (nx * ny)
        val bx = ib % nx
        val by = (ib / nx) % ny
        val bz = ib / (nx * ny)

        // t is defined from corner ca to cb, so pick the right end to start from.
        val fromA = ia == cornerIndex[ca]
        val sx = if (fromA) ax else bx
        val sy = if (fromA) ay else by
        val sz = if (fromA) az else bz
        val ex = if (fromA) bx else ax
        val ey = if (fromA) by else ay
        val ez = if (fromA) bz else az

        // Field values live at CELL CENTRES, so the vertex position carries the same
        // half cell offset; without it every mesh is translated by half a cell.
        val px = originX + (sx + (ex - sx) * t + 0.5f) * cell
        val py = originY + (sy + (ey - sy) * t + 0.5f) * cell
        val pz = originZ + (sz + (ez - sz) * t + 0.5f) * cell

        val n = FloatArray(3)
        gradient(field, nx, ny, nz, sx, sy, sz, n)
        val n2 = FloatArray(3)
        gradient(field, nx, ny, nz, ex, ey, ez, n2)
        var gx = n[0] + (n2[0] - n[0]) * t
        var gy = n[1] + (n2[1] - n[1]) * t
        var gz = n[2] + (n2[2] - n[2]) * t
        // Occupancy rises towards the interior, so the outward normal is downhill.
        val len = sqrt(gx * gx + gy * gy + gz * gz)
        if (len > 1e-6f) {
            gx = -gx / len; gy = -gy / len; gz = -gz / len
        } else {
            gx = 0f; gy = 1f; gz = 0f
        }

        val index = verts.size / 3
        verts.add(px); verts.add(py); verts.add(pz)
        norms.add(gx); norms.add(gy); norms.add(gz)
        colors.sample(px, py, pz, cols)
        cache.put(key, index)
        return index
    }

    private fun gradient(field: FloatArray, nx: Int, ny: Int, nz: Int, x: Int, y: Int, z: Int, out: FloatArray) {
        val xm = if (x > 0) x - 1 else x
        val xp = if (x < nx - 1) x + 1 else x
        val ym = if (y > 0) y - 1 else y
        val yp = if (y < ny - 1) y + 1 else y
        val zm = if (z > 0) z - 1 else z
        val zp = if (z < nz - 1) z + 1 else z
        out[0] = field[(z * ny + y) * nx + xp] - field[(z * ny + y) * nx + xm]
        out[1] = field[(z * ny + yp) * nx + x] - field[(z * ny + ym) * nx + x]
        out[2] = field[(zp * ny + y) * nx + x] - field[(zm * ny + y) * nx + x]
    }

    /** Average colour of the original points near a position. */
    private class ColorGrid(points: PointData, val cell: Float, val ox: Float, val oy: Float, val oz: Float) {
        private var capacity = 1 shl 14
        private var mask = capacity - 1
        private var keys = LongArray(capacity)
        private var r = FloatArray(capacity)
        private var g = FloatArray(capacity)
        private var b = FloatArray(capacity)
        private var n = IntArray(capacity)
        private var size = 0

        init {
            var i = 0
            while (i < points.count) {
                val o = i * 6
                add(
                    points.data[o], points.data[o + 1], points.data[o + 2],
                    points.data[o + 3], points.data[o + 4], points.data[o + 5]
                )
                i++
            }
        }

        private fun key(x: Float, y: Float, z: Float): Long {
            val ix = floor((x - ox) / cell).toInt() + 1048576
            val iy = floor((y - oy) / cell).toInt() + 1048576
            val iz = floor((z - oz) / cell).toInt() + 1048576
            if (ix < 0 || iy < 0 || iz < 0) return Long.MIN_VALUE
            return (ix.toLong() shl 42) or (iy.toLong() shl 21) or iz.toLong()
        }

        private fun slot(k: Long): Int {
            var h = k * -7046029254386353131L
            h = h xor (h ushr 32)
            return h.toInt() and mask
        }

        private fun add(x: Float, y: Float, z: Float, cr: Float, cg: Float, cb: Float) {
            val k = key(x, y, z)
            if (k == Long.MIN_VALUE) return
            val stored = k + 1
            var i = slot(k)
            while (true) {
                val cur = keys[i]
                if (cur == 0L) break
                if (cur == stored) {
                    r[i] += cr; g[i] += cg; b[i] += cb; n[i]++
                    return
                }
                i = (i + 1) and mask
            }
            if ((size + 1) * 10 > capacity * 6) {
                grow()
                i = slot(k)
                while (keys[i] != 0L) i = (i + 1) and mask
            }
            keys[i] = stored
            r[i] = cr; g[i] = cg; b[i] = cb; n[i] = 1
            size++
        }

        private fun grow() {
            val ok = keys; val orr = r; val og = g; val ob = b; val on = n
            val oldCap = capacity
            capacity = capacity shl 1
            mask = capacity - 1
            keys = LongArray(capacity)
            r = FloatArray(capacity); g = FloatArray(capacity); b = FloatArray(capacity)
            n = IntArray(capacity)
            for (j in 0 until oldCap) {
                val k = ok[j]
                if (k == 0L) continue
                var i = slot(k - 1)
                while (keys[i] != 0L) i = (i + 1) and mask
                keys[i] = k
                r[i] = orr[j]; g[i] = og[j]; b[i] = ob[j]; n[i] = on[j]
            }
        }

        private fun lookup(x: Float, y: Float, z: Float, out: FloatArray): Boolean {
            val k = key(x, y, z)
            if (k == Long.MIN_VALUE) return false
            val stored = k + 1
            var i = slot(k)
            while (true) {
                val cur = keys[i]
                if (cur == 0L) return false
                if (cur == stored) {
                    val c = n[i]
                    if (c == 0) return false
                    out[0] = r[i] / c; out[1] = g[i] / c; out[2] = b[i] / c
                    return true
                }
                i = (i + 1) and mask
            }
        }

        private val tmp = FloatArray(3)

        /**
         * Inverse distance weighting across the neighbouring cells. A flat average
         * blurs texture across cell boundaries; weighting by proximity keeps edges
         * such as a skirting board or a leaf against sky reasonably crisp.
         */
        fun sample(x: Float, y: Float, z: Float, out: GrowableFloats) {
            var rs = 0f; var gs = 0f; var bs = 0f; var wsum = 0f
            var dx = -1
            while (dx <= 1) {
                var dy = -1
                while (dy <= 1) {
                    var dz = -1
                    while (dz <= 1) {
                        val sx = x + dx * cell
                        val sy = y + dy * cell
                        val sz = z + dz * cell
                        if (lookup(sx, sy, sz, tmp)) {
                            val d2 = (dx * dx + dy * dy + dz * dz).toFloat()
                            val w = 1f / (0.25f + d2)
                            rs += tmp[0] * w; gs += tmp[1] * w; bs += tmp[2] * w; wsum += w
                        }
                        dz++
                    }
                    dy++
                }
                dx++
            }
            if (wsum > 0f) {
                out.add(rs / wsum); out.add(gs / wsum); out.add(bs / wsum)
            } else {
                out.add(0.72f); out.add(0.73f); out.add(0.76f)
            }
        }
    }
}

/** Growable primitive arrays, to avoid boxing millions of values. */
class GrowableFloats(initial: Int) {
    private var data = FloatArray(initial)
    var size = 0
        private set

    fun add(v: Float) {
        if (size == data.size) data = data.copyOf(data.size * 2)
        data[size++] = v
    }

    fun trimmed(): FloatArray = data.copyOf(size)
}

class GrowableInts(initial: Int) {
    private var data = IntArray(initial)
    var size = 0
        private set

    fun add(v: Int) {
        if (size == data.size) data = data.copyOf(data.size * 2)
        data[size++] = v
    }

    fun trimmedInts(): IntArray = data.copyOf(size)
}

/** Open-addressed long to int map, used to share vertices between triangles. */
class LongIntMap(initial: Int) {
    private var capacity = initial
    private var mask = capacity - 1
    private var keys = LongArray(capacity)
    private var values = IntArray(capacity)
    private var size = 0

    private fun slot(k: Long): Int {
        var h = k * -7046029254386353131L
        h = h xor (h ushr 32)
        return h.toInt() and mask
    }

    fun get(key: Long): Int {
        val stored = key + 1
        var i = slot(key)
        while (true) {
            val cur = keys[i]
            if (cur == 0L) return -1
            if (cur == stored) return values[i]
            i = (i + 1) and mask
        }
    }

    fun put(key: Long, value: Int) {
        val stored = key + 1
        var i = slot(key)
        while (true) {
            val cur = keys[i]
            if (cur == 0L) break
            if (cur == stored) {
                values[i] = value
                return
            }
            i = (i + 1) and mask
        }
        if ((size + 1) * 10 > capacity * 6) {
            grow()
            i = slot(key)
            while (keys[i] != 0L) i = (i + 1) and mask
        }
        keys[i] = stored
        values[i] = value
        size++
    }

    private fun grow() {
        val ok = keys
        val ov = values
        val oldCap = capacity
        capacity = capacity shl 1
        mask = capacity - 1
        keys = LongArray(capacity)
        values = IntArray(capacity)
        for (j in 0 until oldCap) {
            val k = ok[j]
            if (k == 0L) continue
            var i = slot(k - 1)
            while (keys[i] != 0L) i = (i + 1) and mask
            keys[i] = k
            values[i] = ov[j]
        }
    }
}
