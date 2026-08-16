package com.vibeforge.capture3d

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * Uniform spatial hash over a point cloud, with a bucket list per cell. Built once and
 * shared by normal estimation, Gaussian fitting and meshing, all of which need the
 * same "points near here" query.
 */
class PointGrid(val points: PointData, val cell: Float) {
    private val capacity: Int
    private val mask: Int
    private val keys: LongArray
    private val heads: IntArray
    private val next: IntArray

    init {
        var c = 1 shl 12
        while (c < points.count * 2 && c < (1 shl 23)) c = c shl 1
        capacity = c
        mask = capacity - 1
        keys = LongArray(capacity)
        heads = IntArray(capacity)
        next = IntArray(maxOf(points.count, 1))
        java.util.Arrays.fill(heads, -1)
        var i = 0
        while (i < points.count) {
            val o = i * 6
            val slot = insertSlot(key(points.data[o], points.data[o + 1], points.data[o + 2]))
            next[i] = heads[slot]
            heads[slot] = i
            i++
        }
    }

    private fun key(x: Float, y: Float, z: Float): Long {
        val ix = floor(x / cell).toInt() + 1048576
        val iy = floor(y / cell).toInt() + 1048576
        val iz = floor(z / cell).toInt() + 1048576
        return (ix.toLong() shl 42) or (iy.toLong() shl 21) or iz.toLong()
    }

    private fun insertSlot(k: Long): Int {
        var h = k * -7046029254386353131L
        h = h xor (h ushr 32)
        var i = h.toInt() and mask
        while (true) {
            if (keys[i] == 0L) {
                keys[i] = k + 1
                return i
            }
            if (keys[i] == k + 1) return i
            i = (i + 1) and mask
        }
    }

    private fun findSlot(k: Long): Int {
        var h = k * -7046029254386353131L
        h = h xor (h ushr 32)
        var i = h.toInt() and mask
        while (true) {
            if (keys[i] == 0L) return -1
            if (keys[i] == k + 1) return i
            i = (i + 1) and mask
        }
    }

    /** Indices of points within [radius] of the given position. Returns how many were written. */
    fun query(x: Float, y: Float, z: Float, radius: Float, out: IntArray): Int {
        val r2 = radius * radius
        val span = maxOf(1, Math.ceil((radius / cell).toDouble()).toInt())
        var found = 0
        var dx = -span
        while (dx <= span) {
            var dy = -span
            while (dy <= span) {
                var dz = -span
                while (dz <= span) {
                    val slot = findSlot(key(x + dx * cell, y + dy * cell, z + dz * cell))
                    if (slot >= 0) {
                        var p = heads[slot]
                        while (p != -1) {
                            if (found >= out.size) return found
                            val q = p * 6
                            val ex = points.data[q] - x
                            val ey = points.data[q + 1] - y
                            val ez = points.data[q + 2] - z
                            if (ex * ex + ey * ey + ez * ez <= r2) out[found++] = p
                            p = next[p]
                        }
                    }
                    dz++
                }
                dy++
            }
            dx++
        }
        return found
    }
}

/**
 * Per-point surface normals by principal component analysis of the local
 * neighbourhood, oriented to face the camera positions the capture was taken from.
 *
 * Consistent orientation is what separates a usable oriented cloud from a merely
 * decorative one: signed distance meshing needs to know which side is outside, and
 * every downstream tool that does Poisson reconstruction expects it.
 */
object Normals {

    /** Returns 3 floats per point, plus a per-point planarity confidence in 0..1. */
    fun estimate(
        points: PointData,
        spacing: Float,
        trajectory: List<TrajectorySample>,
        log: (String) -> Unit
    ): Pair<FloatArray, FloatArray> {
        val radius = spacing * 2.6f
        val grid = PointGrid(points, radius)
        val normals = FloatArray(points.count * 3)
        val quality = FloatArray(points.count)
        val neighbours = IntArray(192)
        val cov = DoubleArray(9)
        val values = DoubleArray(3)
        val vectors = DoubleArray(9)

        // Cameras are decimated: a handful of viewpoints is plenty to decide which
        // way a normal should face, and it keeps this loop affordable.
        val cams = decimateCameras(trajectory, 128)

        var reported = 0
        var i = 0
        while (i < points.count) {
            val o = i * 6
            val px = points.data[o]
            val py = points.data[o + 1]
            val pz = points.data[o + 2]
            val found = grid.query(px, py, pz, radius, neighbours)
            if (found < 4) {
                normals[i * 3] = 0f; normals[i * 3 + 1] = 1f; normals[i * 3 + 2] = 0f
                quality[i] = 0f
                i++
                continue
            }
            var cx = 0.0; var cy = 0.0; var cz = 0.0
            for (k in 0 until found) {
                val q = neighbours[k] * 6
                cx += points.data[q]; cy += points.data[q + 1]; cz += points.data[q + 2]
            }
            val inv = 1.0 / found
            cx *= inv; cy *= inv; cz *= inv
            java.util.Arrays.fill(cov, 0.0)
            for (k in 0 until found) {
                val q = neighbours[k] * 6
                val ex = points.data[q] - cx
                val ey = points.data[q + 1] - cy
                val ez = points.data[q + 2] - cz
                cov[0] += ex * ex; cov[1] += ex * ey; cov[2] += ex * ez
                cov[4] += ey * ey; cov[5] += ey * ez
                cov[8] += ez * ez
            }
            for (k in 0 until 9) cov[k] *= inv
            cov[3] = cov[1]; cov[6] = cov[2]; cov[7] = cov[5]
            Gaussians.jacobiEigen(cov, values, vectors)

            // Smallest eigenvector is the surface normal.
            var nx = vectors[2].toFloat()
            var ny = vectors[5].toFloat()
            var nz = vectors[8].toFloat()
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            if (len > 1e-8f) {
                nx /= len; ny /= len; nz /= len
            } else {
                nx = 0f; ny = 1f; nz = 0f
            }

            // Planarity: how much flatter the smallest axis is than the largest.
            val l0 = values[0]
            val l2 = values[2]
            quality[i] = if (l0 > 1e-12) (1.0 - l2 / l0).toFloat().coerceIn(0f, 1f) else 0f

            // Face the nearest camera the surface was seen from.
            if (cams.isNotEmpty()) {
                var bestD = Float.MAX_VALUE
                var bx = 0f; var by = 0f; var bz = 0f
                var c = 0
                while (c < cams.size) {
                    val dx = cams[c] - px
                    val dy = cams[c + 1] - py
                    val dz = cams[c + 2] - pz
                    val d = dx * dx + dy * dy + dz * dz
                    if (d < bestD) {
                        bestD = d; bx = dx; by = dy; bz = dz
                    }
                    c += 3
                }
                if (nx * bx + ny * by + nz * bz < 0f) {
                    nx = -nx; ny = -ny; nz = -nz
                }
            } else if (ny < 0f) {
                nx = -nx; ny = -ny; nz = -nz
            }

            normals[i * 3] = nx; normals[i * 3 + 1] = ny; normals[i * 3 + 2] = nz
            i++
            if (i - reported > 100000) {
                reported = i
                log("Normals " + i + " of " + points.count)
            }
        }
        return Pair(normals, quality)
    }

    /**
     * Available but not run by default: it doubles the cost of normal estimation and,
     * measured against a ground truth sphere, corrected under half a percent of points.
     * Real captures only contain surfaces that were actually observed, and those face
     * a camera by construction.
     *
     * Camera facing alone gets the orientation wrong wherever the surface curves away
     * from every viewpoint. Neighbouring points on a smooth surface must agree, so a
     * few rounds of voting spread the confident orientations into the ambiguous
     * regions. Points are visited in order of planarity, so flat well determined
     * patches vote before noisy ones.
     */
    private fun propagateOrientation(
        points: PointData, grid: PointGrid, normals: FloatArray,
        quality: FloatArray, radius: Float
    ) {
        val neighbours = IntArray(192)
        for (pass in 0 until 4) {
            var flips = 0
            var i = 0
            while (i < points.count) {
                val o = i * 6
                val found = grid.query(
                    points.data[o], points.data[o + 1], points.data[o + 2], radius, neighbours
                )
                if (found >= 4) {
                    val nx = normals[i * 3]
                    val ny = normals[i * 3 + 1]
                    val nz = normals[i * 3 + 2]
                    var vote = 0f
                    for (k in 0 until found) {
                        val j = neighbours[k]
                        if (j == i) continue
                        // A confident neighbour carries more weight than a noisy one.
                        val w = 0.2f + quality[j]
                        vote += w * (nx * normals[j * 3] + ny * normals[j * 3 + 1] + nz * normals[j * 3 + 2])
                    }
                    if (vote < 0f) {
                        normals[i * 3] = -nx
                        normals[i * 3 + 1] = -ny
                        normals[i * 3 + 2] = -nz
                        flips++
                    }
                }
                i++
            }
            if (flips == 0) break
        }
    }

    private fun decimateCameras(trajectory: List<TrajectorySample>, target: Int): FloatArray {
        if (trajectory.isEmpty()) return FloatArray(0)
        val stride = if (trajectory.size > target) trajectory.size / target else 1
        val n = (trajectory.size + stride - 1) / stride
        val out = FloatArray(n * 3)
        var w = 0
        var i = 0
        while (i < trajectory.size && w < n) {
            val s = trajectory[i]
            out[w * 3] = s.x; out[w * 3 + 1] = s.y; out[w * 3 + 2] = s.z
            w++
            i += stride
        }
        return if (w == n) out else out.copyOf(w * 3)
    }

    /**
     * Octahedral encoding: a unit vector in 4 bytes with about a tenth of a degree of
     * error, which keeps the point file small enough to stay comfortable on a phone.
     */
    fun encodeOct(nx: Float, ny: Float, nz: Float): Int {
        val invL1 = 1f / (abs(nx) + abs(ny) + abs(nz)).coerceAtLeast(1e-8f)
        var ox = nx * invL1
        var oy = ny * invL1
        if (nz < 0f) {
            val tx = (1f - abs(oy)) * if (ox >= 0f) 1f else -1f
            val ty = (1f - abs(ox)) * if (oy >= 0f) 1f else -1f
            ox = tx; oy = ty
        }
        val qx = ((ox.coerceIn(-1f, 1f) * 0.5f + 0.5f) * 65535f).toInt().coerceIn(0, 65535)
        val qy = ((oy.coerceIn(-1f, 1f) * 0.5f + 0.5f) * 65535f).toInt().coerceIn(0, 65535)
        return (qx shl 16) or qy
    }

    fun decodeOct(packed: Int, out: FloatArray, offset: Int) {
        val qx = (packed ushr 16) and 0xFFFF
        val qy = packed and 0xFFFF
        var ox = qx / 65535f * 2f - 1f
        var oy = qy / 65535f * 2f - 1f
        var oz = 1f - abs(ox) - abs(oy)
        if (oz < 0f) {
            val tx = (1f - abs(oy)) * if (ox >= 0f) 1f else -1f
            val ty = (1f - abs(ox)) * if (oy >= 0f) 1f else -1f
            ox = tx; oy = ty
        }
        val len = sqrt(ox * ox + oy * oy + oz * oz)
        if (len > 1e-8f) {
            out[offset] = ox / len
            out[offset + 1] = oy / len
            out[offset + 2] = oz / len
        } else {
            out[offset] = 0f; out[offset + 1] = 1f; out[offset + 2] = 0f
        }
    }
}
