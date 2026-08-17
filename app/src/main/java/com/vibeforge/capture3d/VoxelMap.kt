package com.vibeforge.capture3d

import kotlin.math.floor

/**
 * Spatial hash of voxels. Each occupied voxel accumulates a weighted sum of the
 * observed world positions and colours, so repeated observations of the same
 * surface average out instead of piling up duplicate points.
 *
 * Open addressing with linear probing over parallel primitive arrays: no per-voxel
 * objects, which matters because a room easily reaches a million voxels.
 */
class VoxelMap(val voxelSize: Float, private val maxEntries: Int) {

    private var capacity = 1 shl 16
    private var mask = capacity - 1
    private var keys = LongArray(capacity)          // 0 means empty; stored value is key + 1
    private var sx = FloatArray(capacity)
    private var sy = FloatArray(capacity)
    private var sz = FloatArray(capacity)
    private var cr = FloatArray(capacity)
    private var cg = FloatArray(capacity)
    private var cb = FloatArray(capacity)
    private var wt = FloatArray(capacity)

    var size = 0
        private set

    /** True once the map has hit its entry budget and refuses to create new voxels. */
    var full = false
        private set

    private val invVoxel = 1f / voxelSize
    private val columns = LongSet(1 shl 15)

    private fun keyFor(x: Float, y: Float, z: Float): Long {
        val ix = floor(x * invVoxel).toInt() + OFFSET
        val iy = floor(y * invVoxel).toInt() + OFFSET
        val iz = floor(z * invVoxel).toInt() + OFFSET
        if (ix < 0 || iy < 0 || iz < 0 || ix >= RANGE || iy >= RANGE || iz >= RANGE) return Long.MIN_VALUE
        return (ix.toLong() shl 42) or (iy.toLong() shl 21) or iz.toLong()
    }

    private fun slotFor(key: Long): Int {
        var h = key * -7046029254386353131L
        h = h xor (h ushr 32)
        return h.toInt() and mask
    }

    /**
     * Merges one observation. Returns true when this created a new voxel,
     * which the caller uses as a "how much of this frame was new" signal.
     */
    fun add(x: Float, y: Float, z: Float, r: Float, g: Float, b: Float, w: Float): Boolean {
        val key = keyFor(x, y, z)
        if (key == Long.MIN_VALUE) return false
        val stored = key + 1
        var i = slotFor(key)
        while (true) {
            val k = keys[i]
            if (k == 0L) break
            if (k == stored) {
                sx[i] += x * w; sy[i] += y * w; sz[i] += z * w
                cr[i] += r * w; cg[i] += g * w; cb[i] += b * w
                wt[i] += w
                return false
            }
            i = (i + 1) and mask
        }
        if (size >= maxEntries) {
            full = true
            return false
        }
        if ((size + 1) * 10 > capacity * 6) {
            grow()
            i = slotFor(key)
            while (keys[i] != 0L) i = (i + 1) and mask
        }
        keys[i] = stored
        sx[i] = x * w; sy[i] = y * w; sz[i] = z * w
        cr[i] = r * w; cg[i] = g * w; cb[i] = b * w
        wt[i] = w
        size++
        columns.add(columnKey(x, z))
        return true
    }

    private fun columnKey(x: Float, z: Float): Long {
        val ix = floor(x * 10f).toInt() + OFFSET
        val iz = floor(z * 10f).toInt() + OFFSET
        return (ix.toLong() shl 32) or (iz.toLong() and 0xFFFFFFFFL)
    }

    /** Rough floor area covered, in square metres, from 10 cm columns. */
    fun areaM2(): Float = columns.size * 0.01f

    private fun grow() {
        val oldKeys = keys
        val oldSx = sx; val oldSy = sy; val oldSz = sz
        val oldCr = cr; val oldCg = cg; val oldCb = cb; val oldWt = wt
        val oldCap = capacity

        capacity = capacity shl 1
        mask = capacity - 1
        keys = LongArray(capacity)
        sx = FloatArray(capacity); sy = FloatArray(capacity); sz = FloatArray(capacity)
        cr = FloatArray(capacity); cg = FloatArray(capacity); cb = FloatArray(capacity)
        wt = FloatArray(capacity)

        for (j in 0 until oldCap) {
            val k = oldKeys[j]
            if (k == 0L) continue
            var i = slotFor(k - 1)
            while (keys[i] != 0L) i = (i + 1) and mask
            keys[i] = k
            sx[i] = oldSx[j]; sy[i] = oldSy[j]; sz[i] = oldSz[j]
            cr[i] = oldCr[j]; cg[i] = oldCg[j]; cb[i] = oldCb[j]
            wt[i] = oldWt[j]
        }
    }

    /**
     * Writes the averaged voxel centres into [dst] as interleaved
     * x, y, z, r, g, b floats. Returns the number of points written.
     * [maxPoints] decimates evenly when the map is larger than the target.
     */
    fun snapshot(dst: FloatArray, maxPoints: Int): Int {
        var stride = 1
        if (size > maxPoints && maxPoints > 0) stride = (size + maxPoints - 1) / maxPoints
        var written = 0
        var seen = 0
        var o = 0
        val limit = dst.size / 6
        for (i in 0 until capacity) {
            if (keys[i] == 0L) continue
            if (stride > 1 && (seen++ % stride) != 0) continue
            if (written >= limit) break
            val w = wt[i]
            if (w <= 0f) continue
            dst[o] = sx[i] / w
            dst[o + 1] = sy[i] / w
            dst[o + 2] = sz[i] / w
            dst[o + 3] = (cr[i] / w).coerceIn(0f, 1f)
            dst[o + 4] = (cg[i] / w).coerceIn(0f, 1f)
            dst[o + 5] = (cb[i] / w).coerceIn(0f, 1f)
            o += 6
            written++
        }
        return written
    }

    /**
     * Weighted centroid of the occupied voxel nearest to a position, searching a cube
     * of [radiusVoxels] around it. Used by the pose aligner to register each incoming
     * frame against the map before fusing it.
     */
    fun nearestCentroid(x: Float, y: Float, z: Float, radiusVoxels: Int, out: FloatArray): Boolean {
        val bx = kotlin.math.floor(x * invVoxel).toInt()
        val by = kotlin.math.floor(y * invVoxel).toInt()
        val bz = kotlin.math.floor(z * invVoxel).toInt()
        var bestD2 = Float.MAX_VALUE
        var found = false
        var dz = -radiusVoxels
        while (dz <= radiusVoxels) {
            var dy = -radiusVoxels
            while (dy <= radiusVoxels) {
                var dx = -radiusVoxels
                while (dx <= radiusVoxels) {
                    val ix = bx + dx + OFFSET
                    val iy = by + dy + OFFSET
                    val iz = bz + dz + OFFSET
                    if (ix in 0 until RANGE && iy in 0 until RANGE && iz in 0 until RANGE) {
                        val key = (ix.toLong() shl 42) or (iy.toLong() shl 21) or iz.toLong()
                        val stored = key + 1
                        var slot = slotFor(key)
                        while (true) {
                            val k = keys[slot]
                            if (k == 0L) break
                            if (k == stored) {
                                val w = wt[slot]
                                if (w > 0f) {
                                    val cxv = sx[slot] / w
                                    val cyv = sy[slot] / w
                                    val czv = sz[slot] / w
                                    val ex = cxv - x; val ey = cyv - y; val ez = czv - z
                                    val d2 = ex * ex + ey * ey + ez * ez
                                    if (d2 < bestD2) {
                                        bestD2 = d2
                                        out[0] = cxv; out[1] = cyv; out[2] = czv
                                        found = true
                                    }
                                }
                                break
                            }
                            slot = (slot + 1) and mask
                        }
                    }
                    dx++
                }
                dy++
            }
            dz++
        }
        return found
    }

    companion object {
        private const val OFFSET = 1 shl 20
        private const val RANGE = 1 shl 21
    }
}

/** Minimal open-addressing set of longs, used for floor-area columns. */
class LongSet(initial: Int) {
    private var capacity = initial
    private var mask = capacity - 1
    private var keys = LongArray(capacity)
    var size = 0
        private set

    fun add(key: Long): Boolean {
        val stored = key + 1
        var i = slot(key)
        while (true) {
            val k = keys[i]
            if (k == 0L) break
            if (k == stored) return false
            i = (i + 1) and mask
        }
        if ((size + 1) * 10 > capacity * 6) {
            grow()
            i = slot(key)
            while (keys[i] != 0L) i = (i + 1) and mask
        }
        keys[i] = stored
        size++
        return true
    }

    private fun slot(key: Long): Int {
        var h = key * -7046029254386353131L
        h = h xor (h ushr 32)
        return h.toInt() and mask
    }

    private fun grow() {
        val old = keys
        val oldCap = capacity
        capacity = capacity shl 1
        mask = capacity - 1
        keys = LongArray(capacity)
        for (j in 0 until oldCap) {
            val k = old[j]
            if (k == 0L) continue
            var i = slot(k - 1)
            while (keys[i] != 0L) i = (i + 1) and mask
            keys[i] = k
        }
    }
}
