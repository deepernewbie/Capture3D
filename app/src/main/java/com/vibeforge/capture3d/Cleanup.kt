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
