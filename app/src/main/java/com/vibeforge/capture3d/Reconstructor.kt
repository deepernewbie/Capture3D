package com.vibeforge.capture3d

import java.nio.FloatBuffer
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

enum class Quality(
    val label: String,
    val voxelSize: Float,
    val maxPoints: Int,
    val depthStride: Int,
    val minConfidence: Int,
    val previewPoints: Int,
    val keyframeDist: Float,
    val keyframeAngle: Float,
    val minIntervalMs: Long
) {
    FAST("Fast", 0.035f, 400_000, 3, 160, 220_000, 0.08f, 0.14f, 400),
    BALANCED("Balanced", 0.025f, 800_000, 2, 140, 350_000, 0.05f, 0.10f, 300),
    HIGH("High quality", 0.018f, 1_400_000, 1, 120, 500_000, 0.035f, 0.07f, 250);

    companion object {
        fun byName(s: String?): Quality = values().firstOrNull { it.name == s } ?: BALANCED
    }
}

/**
 * One keyframe's worth of raw data, copied out of ARCore images so the images can be
 * released immediately. Instances are pooled: nothing here is allocated per frame
 * once the pool has warmed up.
 */
class DepthJob {
    var depth: ShortArray = ShortArray(0)
    var conf: ByteArray = ByteArray(0)
    var hasConf = false
    var confRow = 0
    var confPix = 1
    var dw = 0
    var dh = 0
    var fx = 0f
    var fy = 0f
    var cx = 0f
    var cy = 0f
    val cam = FloatArray(16)          // camera-to-world, column major

    var y: ByteArray = ByteArray(0)
    var u: ByteArray = ByteArray(0)
    var v: ByteArray = ByteArray(0)
    var yRow = 0
    var uRow = 0
    var vRow = 0
    var uPix = 1
    var vPix = 1
    var cw = 0
    var ch = 0
    var hasColor = false

    // The depth image covers the camera texture, which is usually a crop of the CPU
    // image, so colour lookups have to go through this row range rather than the
    // full image height.
    var colorMinY = 0
    var colorRegionHeight = 0

    fun ensureDepth(n: Int) {
        if (depth.size < n) depth = ShortArray(n)
    }

    fun ensureConf(n: Int) {
        if (conf.size < n) conf = ByteArray(n)
    }

    fun ensureColor(ySize: Int, uSize: Int, vSize: Int) {
        if (y.size < ySize) y = ByteArray(ySize)
        if (u.size < uSize) u = ByteArray(uSize)
        if (v.size < vSize) v = ByteArray(vSize)
    }
}

class CaptureStats {
    var tracking = "Starting"
    var trackingGood = false
    var depthMode = "unknown"
    var points = 0
    var validRatio = 0f
    var newRatio = 0f
    var keyframes = 0
    var dropped = 0
    var areaM2 = 0f
    var guidance = "Point the camera at the scene"
    var elapsedMs = 0L
    var mapFull = false
}

/**
 * Owns the voxel map and does all depth filtering and fusion on its own thread.
 * The GL thread only hands over pooled jobs and reads the finished preview buffer.
 */
class Reconstructor(private val quality: Quality, private val batterySaver: Boolean) {

    val map = VoxelMap(quality.voxelSize, quality.maxPoints)

    /** Held for a whole job or a whole snapshot, never per point. */
    private val mapLock = Object()

    private val queue = ArrayBlockingQueue<DepthJob>(3)
    private val pool = ArrayBlockingQueue<DepthJob>(5)
    private val droppedCount = AtomicInteger(0)

    @Volatile private var running = false
    private var thread: Thread? = null

    /** Local origin: the first tracked camera position. All stored geometry is relative to it. */
    @Volatile var originSet = false
    var originX = 0f
        private set
    var originY = 0f
        private set
    var originZ = 0f
        private set

    @Volatile var lastValidRatio = 0f
    @Volatile var lastNewRatio = 0f
    @Volatile var integrated = 0

    // Preview buffer, shared with the GL thread under previewLock.
    val previewLock = Object()
    private val previewMax = if (batterySaver) quality.previewPoints / 2 else quality.previewPoints
    private val previewArray = FloatArray(previewMax * 6)
    val previewBuffer: FloatBuffer = GlUtil.directFloatBuffer(previewMax * 6)
    var previewCount = 0
        private set
    var previewDirty = false

    private var lastPreviewMs = 0L

    fun setOrigin(x: Float, y: Float, z: Float) {
        if (originSet) return
        originX = x; originY = y; originZ = z
        originSet = true
    }

    fun start() {
        if (running) return
        running = true
        val t = Thread({ loop() }, "reconstruction")
        t.priority = Thread.NORM_PRIORITY - 1
        thread = t
        t.start()
    }

    fun stop() {
        running = false
        thread?.interrupt()
        thread = null
    }

    fun obtain(): DepthJob = pool.poll() ?: DepthJob()

    /** Never blocks the capture thread: a full queue drops the oldest pending job. */
    fun submit(job: DepthJob) {
        if (!queue.offer(job)) {
            val old = queue.poll()
            droppedCount.incrementAndGet()
            if (old != null) pool.offer(old)
            queue.offer(job)
        }
    }

    fun dropped(): Int = droppedCount.get()

    private fun loop() {
        while (running) {
            val job = try {
                queue.poll(200, java.util.concurrent.TimeUnit.MILLISECONDS)
            } catch (e: InterruptedException) {
                null
            } ?: continue
            try {
                synchronized(mapLock) { process(job) }
            } catch (t: Throwable) {
                Diag.note("Reconstruction error: " + t.javaClass.simpleName + " " + (t.message ?: ""))
            } finally {
                pool.offer(job)
            }
            maybeBuildPreview()
        }
    }

    private fun process(job: DepthJob) {
        val d = job.depth
        val c = job.conf
        val m = job.cam
        val dw = job.dw
        val dh = job.dh
        val stride = quality.depthStride
        val minConf = quality.minConfidence

        var total = 0
        var valid = 0
        var fresh = 0

        var v = 0
        while (v < dh) {
            var u = 0
            val rowBase = v * dw
            while (u < dw) {
                total++
                val idx = rowBase + u
                val mm = d[idx].toInt() and 0xFFFF
                if (mm == 0) { u += stride; continue }
                val z = mm * 0.001f
                if (z < MIN_RANGE || z > MAX_RANGE) { u += stride; continue }
                var confValue = 255
                if (job.hasConf) {
                    val ci = v * job.confRow + u * job.confPix
                    if (ci >= 0 && ci < c.size) confValue = c[ci].toInt() and 0xFF
                    if (confValue < minConf) { u += stride; continue }
                }
                // Spatial consistency: drop pixels sitting on a depth discontinuity,
                // which is where most stretched-out garbage geometry comes from.
                if (u + stride < dw) {
                    val n = d[idx + stride].toInt() and 0xFFFF
                    if (n != 0 && abs(n - mm) > 40 + mm * 0.04f) { u += stride; continue }
                }
                if (v + stride < dh) {
                    val n = d[idx + stride * dw].toInt() and 0xFFFF
                    if (n != 0 && abs(n - mm) > 40 + mm * 0.04f) { u += stride; continue }
                }
                valid++

                // Depth pixel to camera space. ARCore camera space is +X right, +Y up, -Z forward.
                val xc = (u + 0.5f - job.cx) * z / job.fx
                val yc = -(v + 0.5f - job.cy) * z / job.fy
                val zc = -z

                var wx = m[0] * xc + m[4] * yc + m[8] * zc + m[12]
                var wy = m[1] * xc + m[5] * yc + m[9] * zc + m[13]
                var wz = m[2] * xc + m[6] * yc + m[10] * zc + m[14]
                wx -= originX; wy -= originY; wz -= originZ

                var r = 0.72f; var g = 0.74f; var b = 0.78f
                if (job.hasColor) {
                    val region = if (job.colorRegionHeight > 0) job.colorRegionHeight else job.ch
                    val cu = (u * job.cw / dw).coerceIn(0, job.cw - 1)
                    val cv = (job.colorMinY + v * region / dh).coerceIn(0, job.ch - 1)
                    val yi = cv * job.yRow + cu
                    val uvRow = cv shr 1
                    val uvCol = cu shr 1
                    val ui = uvRow * job.uRow + uvCol * job.uPix
                    val vi = uvRow * job.vRow + uvCol * job.vPix
                    if (yi < job.y.size && ui < job.u.size && vi < job.v.size) {
                        val yf = (job.y[yi].toInt() and 0xFF) / 255f
                        val uf = (job.u[ui].toInt() and 0xFF) * 0.872f / 255f - 0.436f
                        val vf = (job.v[vi].toInt() and 0xFF) * 1.230f / 255f - 0.615f
                        r = (yf + 1.13983f * vf).coerceIn(0f, 1f)
                        g = (yf - 0.39465f * uf - 0.58060f * vf).coerceIn(0f, 1f)
                        b = (yf + 2.03211f * uf).coerceIn(0f, 1f)
                    }
                }

                // Closer, higher-confidence samples carry more weight.
                var w = 1f / (z * z)
                if (job.hasConf) w *= confValue / 255f
                if (w > 8f) w = 8f
                if (w < 0.02f) w = 0.02f

                if (map.add(wx, wy, wz, r, g, b, w)) fresh++
                u += stride
            }
            v += stride
        }

        lastValidRatio = if (total > 0) valid.toFloat() / total else 0f
        lastNewRatio = if (valid > 0) fresh.toFloat() / valid else 0f
        integrated++
    }

    private fun maybeBuildPreview() {
        val now = System.currentTimeMillis()
        val interval = if (batterySaver) 1600L else 700L
        if (now - lastPreviewMs < interval) return
        lastPreviewMs = now
        val n = map.snapshot(previewArray, previewMax)
        synchronized(previewLock) {
            previewBuffer.clear()
            previewBuffer.put(previewArray, 0, n * 6)
            previewBuffer.position(0)
            previewCount = n
            previewDirty = true
        }
    }

    /** Full-resolution snapshot for saving. Allocates once, at the end of a capture. */
    fun fullSnapshot(): Pair<FloatArray, Int> = synchronized(mapLock) {
        val arr = FloatArray(map.size * 6)
        val n = map.snapshot(arr, map.size)
        Pair(arr, n)
    }

    companion object {
        const val MIN_RANGE = 0.25f
        const val MAX_RANGE = 5.5f
    }
}
