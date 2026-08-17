package com.vibeforge.capture3d

import kotlin.math.floor

/**
 * Removes the haze of stray points that depth sensors produce at object edges and
 * on reflective or distant surfaces. Real surfaces are dense: a point sitting in a
 * neighbourhood that contains almost nothing else is nearly always noise.
 *
 * Works on a coarse occupancy grid rather than per-point distances, so a million
 * points still clean up in about a second on a phone.
 */
object Cleanup {

    /**
     * Keeps points whose 3x3x3 cell neighbourhood holds at least [minNeighbourhood]
     * points in total. Returns a new PointData; the input is left untouched.
     */
    fun densityFilter(src: PointData, cell: Float, minNeighbourhood: Int): PointData {
        if (src.count == 0) return src
        val table = CellCounts(src.count)
        val inv = 1f / cell

        var i = 0
        while (i < src.count) {
            val o = i * 6
            table.increment(key(src.data[o], src.data[o + 1], src.data[o + 2], inv))
            i++
        }

        table.computeNeighbourhoodSums()

        var kept = 0
        val keep = BooleanArray(src.count)
        i = 0
        while (i < src.count) {
            val o = i * 6
            val slot = table.find(key(src.data[o], src.data[o + 1], src.data[o + 2], inv))
            if (slot >= 0 && table.sums[slot] >= minNeighbourhood) {
                keep[i] = true
                kept++
            }
            i++
        }

        if (kept == src.count) return src
        val out = FloatArray(kept * 6)
        var w = 0
        i = 0
        while (i < src.count) {
            if (keep[i]) {
                System.arraycopy(src.data, i * 6, out, w * 6, 6)
                w++
            }
            i++
        }
        val result = PointData(out, kept)
        result.computeBounds()
        return result
    }

    /**
     * Collapses doubled surfaces from tracking drift back into one sheet.
     *
     * Each point is pulled toward the weighted best-fit plane of its neighbourhood.
     * When drift has written the same wall twice a few centimetres apart, the fitted
     * plane runs between the two copies, and both collapse onto it. Movement is only
     * along the local normal, so texture and in-plane detail stay where they are.
     */
    fun tighten(src: PointData, radius: Float, iterations: Int, strength: Float): PointData {
        if (src.count < 200) return src
        val out = src.data.copyOf()
        val cov = DoubleArray(9)
        val evals = DoubleArray(3)
        val evecs = DoubleArray(9)

        for (pass in 0 until iterations) {
            val grid = java.util.HashMap<Long, IntArray>()
            val counts = java.util.HashMap<Long, Int>()
            val inv = 1f / radius
            var i = 0
            while (i < src.count) {
                val o = i * 6
                val k = key(out[o], out[o + 1], out[o + 2], inv)
                counts[k] = (counts[k] ?: 0) + 1
                i++
            }
            for ((k, c) in counts) grid[k] = IntArray(c)
            val fill = java.util.HashMap<Long, Int>()
            i = 0
            while (i < src.count) {
                val o = i * 6
                val k = key(out[o], out[o + 1], out[o + 2], inv)
                val arr = grid[k]!!
                val at = fill[k] ?: 0
                arr[at] = i
                fill[k] = at + 1
                i++
            }

            val next = out.copyOf()
            val r2 = radius * radius
            i = 0
            while (i < src.count) {
                val o = i * 6
                val px = out[o]; val py = out[o + 1]; val pz = out[o + 2]
                var mx = 0.0; var my = 0.0; var mz = 0.0
                var wsum = 0.0
                var found = 0
                var gx = -1
                while (gx <= 1) {
                    var gy = -1
                    while (gy <= 1) {
                        var gz = -1
                        while (gz <= 1) {
                            val cellArr = grid[key(
                                px + gx * radius, py + gy * radius, pz + gz * radius, inv
                            )]
                            if (cellArr != null) {
                                for (j in cellArr) {
                                    val q = j * 6
                                    val ex = out[q] - px
                                    val ey = out[q + 1] - py
                                    val ez = out[q + 2] - pz
                                    val d2 = ex * ex + ey * ey + ez * ez
                                    if (d2 < r2) {
                                        val w = 1.0 - d2 / r2
                                        mx += out[q] * w; my += out[q + 1] * w; mz += out[q + 2] * w
                                        wsum += w
                                        found++
                                    }
                                }
                            }
                            gz++
                        }
                        gy++
                    }
                    gx++
                }
                if (found >= 8 && wsum > 1e-9) {
                    mx /= wsum; my /= wsum; mz /= wsum
                    // Second pass over the same neighbours for the covariance.
                    java.util.Arrays.fill(cov, 0.0)
                    var gx2 = -1
                    while (gx2 <= 1) {
                        var gy2 = -1
                        while (gy2 <= 1) {
                            var gz2 = -1
                            while (gz2 <= 1) {
                                val cellArr = grid[key(
                                    px + gx2 * radius, py + gy2 * radius, pz + gz2 * radius, inv
                                )]
                                if (cellArr != null) {
                                    for (j in cellArr) {
                                        val q = j * 6
                                        val ex0 = out[q] - px
                                        val ey0 = out[q + 1] - py
                                        val ez0 = out[q + 2] - pz
                                        if (ex0 * ex0 + ey0 * ey0 + ez0 * ez0 < r2) {
                                            val ex = out[q] - mx
                                            val ey = out[q + 1] - my
                                            val ez = out[q + 2] - mz
                                            cov[0] += ex * ex; cov[1] += ex * ey; cov[2] += ex * ez
                                            cov[4] += ey * ey; cov[5] += ey * ez
                                            cov[8] += ez * ez
                                        }
                                    }
                                }
                                gz2++
                            }
                            gy2++
                        }
                        gx2++
                    }
                    cov[3] = cov[1]; cov[6] = cov[2]; cov[7] = cov[5]
                    Gaussians.jacobiEigen(cov, evals, evecs)
                    // Smallest eigenvector is the plane normal (column 2).
                    val nx = evecs[2]; val ny = evecs[5]; val nz = evecs[8]
                    val dist = (px - mx) * nx + (py - my) * ny + (pz - mz) * nz
                    val move = (dist * strength).toFloat()
                    next[o] = px - (nx * move).toFloat()
                    next[o + 1] = py - (ny * move).toFloat()
                    next[o + 2] = pz - (nz * move).toFloat()
                }
                i++
            }
            System.arraycopy(next, 0, out, 0, out.size)
        }
        val result = PointData(out, src.count)
        result.normals = src.normals
        result.computeBounds()
        return result
    }

    private fun key(x: Float, y: Float, z: Float, inv: Float): Long {
        val ix = floor(x * inv).toInt() + OFFSET
        val iy = floor(y * inv).toInt() + OFFSET
        val iz = floor(z * inv).toInt() + OFFSET
        if (ix < 0 || iy < 0 || iz < 0 || ix >= RANGE || iy >= RANGE || iz >= RANGE) return INVALID
        return (ix.toLong() shl 42) or (iy.toLong() shl 21) or iz.toLong()
    }

    private const val OFFSET = 1 shl 20
    private const val RANGE = 1 shl 21
    private const val INVALID = Long.MIN_VALUE

    /** Open-addressed long to count map, with a parallel array for neighbourhood totals. */
    private class CellCounts(expectedPoints: Int) {
        private var capacity = tableSizeFor(expectedPoints)
        private var mask = capacity - 1
        private var keys = LongArray(capacity)
        private var counts = IntArray(capacity)
        var sums = IntArray(capacity)
            private set
        private var size = 0

        private fun tableSizeFor(points: Int): Int {
            var c = 1 shl 12
            while (c < points * 2 && c < (1 shl 22)) c = c shl 1
            return c
        }

        private fun slotFor(key: Long): Int {
            var h = key * -7046029254386353131L
            h = h xor (h ushr 32)
            return h.toInt() and mask
        }

        fun increment(key: Long) {
            if (key == INVALID) return
            val stored = key + 1
            var i = slotFor(key)
            while (true) {
                val k = keys[i]
                if (k == 0L) break
                if (k == stored) {
                    counts[i]++
                    return
                }
                i = (i + 1) and mask
            }
            if ((size + 1) * 10 > capacity * 6) {
                grow()
                i = slotFor(key)
                while (keys[i] != 0L) i = (i + 1) and mask
            }
            keys[i] = stored
            counts[i] = 1
            size++
        }

        fun find(key: Long): Int {
            if (key == INVALID) return -1
            val stored = key + 1
            var i = slotFor(key)
            while (true) {
                val k = keys[i]
                if (k == 0L) return -1
                if (k == stored) return i
                i = (i + 1) and mask
            }
        }

        private fun countAt(key: Long): Int {
            val slot = find(key)
            return if (slot < 0) 0 else counts[slot]
        }

        /** One pass over occupied cells, so each neighbourhood is summed once. */
        fun computeNeighbourhoodSums() {
            sums = IntArray(capacity)
            for (i in 0 until capacity) {
                val stored = keys[i]
                if (stored == 0L) continue
                val k = stored - 1
                val ix = ((k ushr 42) and 0x1FFFFFL).toInt()
                val iy = ((k ushr 21) and 0x1FFFFFL).toInt()
                val iz = (k and 0x1FFFFFL).toInt()
                var total = 0
                var dx = -1
                while (dx <= 1) {
                    var dy = -1
                    while (dy <= 1) {
                        var dz = -1
                        while (dz <= 1) {
                            val nx = ix + dx
                            val ny = iy + dy
                            val nz = iz + dz
                            if (nx in 0 until RANGE && ny in 0 until RANGE && nz in 0 until RANGE) {
                                total += countAt(
                                    (nx.toLong() shl 42) or (ny.toLong() shl 21) or nz.toLong()
                                )
                            }
                            dz++
                        }
                        dy++
                    }
                    dx++
                }
                sums[i] = total
            }
        }

        private fun grow() {
            val oldKeys = keys
            val oldCounts = counts
            val oldCap = capacity
            capacity = capacity shl 1
            mask = capacity - 1
            keys = LongArray(capacity)
            counts = IntArray(capacity)
            for (j in 0 until oldCap) {
                val k = oldKeys[j]
                if (k == 0L) continue
                var i = slotFor(k - 1)
                while (keys[i] != 0L) i = (i + 1) and mask
                keys[i] = k
                counts[i] = oldCounts[j]
            }
        }
    }
}
