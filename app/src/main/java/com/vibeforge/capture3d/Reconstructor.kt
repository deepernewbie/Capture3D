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
    FAST("Fast", 0.035f, 400_000, 3, 100, 220_000, 0.08f, 0.14f, 400),
    BALANCED("Balanced", 0.025f, 800_000, 2, 60, 350_000, 0.05f, 0.10f, 300),
    HIGH("High quality", 0.018f, 1_400_000, 1, 40, 500_000, 0.035f, 0.07f, 250),
    // Finest voxels the phone can hold. Worth it for a single room or one object,
    // where 1.4 cm detail survives; over a large space it just runs out of budget.
    ULTRA("Ultra detail", 0.014f, 2_000_000, 1, 30, 500_000, 0.025f, 0.05f, 200);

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

    // Everything below exists so a failure is readable on the phone itself.
    var depthW = 0
    var depthH = 0
    var sampled = 0
    var valid = 0
    var rejZero = 0
    var rejRange = 0
    var rejConf = 0
    var rejEdge = 0
    var rejGrazing = 0
    var filters = ""
    var lastProblem = ""

    fun diagnostics(): String {
        val sb = StringBuilder()
        sb.append("Depth image: ").append(depthW).append(" x ").append(depthH).append('\n')
        sb.append("Keyframes accepted: ").append(keyframes)
        if (dropped > 0) sb.append("  (").append(dropped).append(" dropped)")
        sb.append('\n')
        sb.append("Last frame sampled ").append(sampled).append(" pixels, kept ").append(valid).append('\n')
        sb.append("Rejected — no depth: ").append(rejZero)
        sb.append(", out of range: ").append(rejRange)
        sb.append(", low confidence: ").append(rejConf)
        sb.append(", edge: ").append(rejEdge)
        sb.append(", grazing: ").append(rejGrazing).append('\n')
        sb.append("Filters: ").append(filters).append('\n')
        sb.append("Points fused: ").append(points).append('\n')
        sb.append("Depth mode: ").append(depthMode).append('\n')
        if (lastProblem.isNotEmpty()) sb.append("Last problem: ").append(lastProblem).append('\n')
        val log = Diag.dump()
        if (log.isNotEmpty()) sb.append("\nLog:\n").append(log)
        return sb.toString()
    }
}

/**
 * Owns the voxel map and does all depth filtering and fusion on its own thread.
 * The GL thread only hands over pooled jobs and reads the finished preview buffer.
 */
class Reconstructor(private val quality: Quality, private val batterySaver: Boolean) {

    val map = VoxelMap(quality.voxelSize, quality.maxPoints)

    /** Registers every frame against the map before it is fused, cancelling drift. */
    val aligner = PoseAligner(map, quality.voxelSize)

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

    // Filters start strict and loosen themselves if a device produces nothing,
    // because a capture that silently returns zero points is the worst outcome.
    @Volatile var confThreshold = quality.minConfidence
    @Volatile var edgeFilter = true
    @Volatile var minRangeM = 0.25f
    @Volatile var maxRangeM = 5.5f
    private var starvedFrames = 0

    @Volatile var lastValidRatio = 0f
    @Volatile var lastNewRatio = 0f
    @Volatile var integrated = 0

    // Per-frame accounting, surfaced in the capture HUD.
    @Volatile var lastSampled = 0
    @Volatile var lastValid = 0
    @Volatile var rejZero = 0
    @Volatile var rejRange = 0
    @Volatile var rejConf = 0
    @Volatile var rejEdge = 0

    fun filterSummary(): String {
        val sb = StringBuilder()
        sb.append("confidence ≥ ").append(confThreshold)
        sb.append(", range ").append(String.format("%.2f", minRangeM))
        sb.append("–").append(String.format("%.1f", maxRangeM)).append(" m")
        sb.append(if (edgeFilter) ", edge filter on" else ", edge filter off")
        return sb.toString()
    }

    // Preview buffer, shared with the GL thread under previewLock.
    val previewLock = Object()
    private val previewMax = if (batterySaver) quality.previewPoints / 2 else quality.previewPoints
    private val previewArray = FloatArray(previewMax * 6)
    val previewBuffer: FloatBuffer = GlUtil.directFloatBuffer(previewMax * 6)
    var previewCount = 0
        private set
    var previewDirty = false

    private var lastPreviewMs = 0L

    // Training views for photometric refinement. Small and few: they exist to correct
    // colour, not to reconstruct, and they have to survive in memory during a capture.
    private val keyframeImages = ArrayList<KeyframeImage>()
    private var colorFramesSeen = 0

    fun keyframeImages(): List<KeyframeImage> = synchronized(keyframeImages) {
        ArrayList(keyframeImages)
    }

    fun keyframeImageCount(): Int = synchronized(keyframeImages) { keyframeImages.size }
    private var filtered = ShortArray(0)

    @Volatile var rejGrazing = 0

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

    /**
     * Edge preserving smoothing of the depth image before anything is unprojected.
     *
     * Depth noise is the dominant source of surface roughness, and averaging it away
     * in image space is far cheaper than trying to repair the geometry afterwards.
     * Samples are only mixed with neighbours at a similar depth, so real edges stay
     * sharp instead of being pulled into a slope.
     */
    private fun bilateral(src: ShortArray, dst: ShortArray, dw: Int, dh: Int) {
        var v = 0
        while (v < dh) {
            var u = 0
            val row = v * dw
            while (u < dw) {
                val idx = row + u
                val centre = src[idx].toInt() and 0xFFFF
                if (centre == 0) {
                    dst[idx] = 0
                    u++
                    continue
                }
                val threshold = 30f + centre * 0.03f
                var sum = 0f
                var wsum = 0f
                var dv = -2
                while (dv <= 2) {
                    val vv = v + dv
                    if (vv in 0 until dh) {
                        var du = -2
                        while (du <= 2) {
                            val uu = u + du
                            if (uu in 0 until dw) {
                                val n = src[vv * dw + uu].toInt() and 0xFFFF
                                if (n != 0 && abs(n - centre) < threshold) {
                                    val w = SPATIAL[(dv + 2) * 5 + (du + 2)]
                                    sum += n * w
                                    wsum += w
                                }
                            }
                            du++
                        }
                    }
                    dv++
                }
                dst[idx] = if (wsum > 0f) (sum / wsum).toInt().toShort() else centre.toShort()
                u++
            }
            v++
        }
    }

    /** Synchronous entry for tests; production goes through the worker queue. */
    fun processForTest(job: DepthJob) = process(job)

    private fun process(job: DepthJob) {
        if (filtered.size < job.dw * job.dh) filtered = ShortArray(job.dw * job.dh)
        bilateral(job.depth, filtered, job.dw, job.dh)
        // Fix the pose against the existing map before anything is fused with it.
        // Uses the filtered depth so noise does not pull the alignment.
        System.arraycopy(filtered, 0, job.depth, 0, job.dw * job.dh)
        aligner.align(job, originX, originY, originZ)
        val d = filtered
        val c = job.conf
        val m = job.cam
        val dw = job.dw
        val dh = job.dh
        // Raw depth images are small (often 160x120). Skipping pixels there throws away
        // most of the little data there is, so only stride on genuinely large images.
        val stride = if (dw * dh <= 60_000) 1 else quality.depthStride
        val minConf = confThreshold
        val useEdge = edgeFilter
        val near = minRangeM
        val far = maxRangeM

        var sampled = 0
        var valid = 0
        var fresh = 0
        var zero = 0
        var outRange = 0
        var lowConf = 0
        var edgeCut = 0
        var grazing = 0

        var v = 0
        while (v < dh) {
            var u = 0
            val rowBase = v * dw
            while (u < dw) {
                sampled++
                val idx = rowBase + u
                val mm = d[idx].toInt() and 0xFFFF
                if (mm == 0) { zero++; u += stride; continue }
                val z = mm * 0.001f
                if (z < near || z > far) { outRange++; u += stride; continue }
                var confValue = 255
                if (job.hasConf) {
                    confValue = c[idx].toInt() and 0xFF
                    if (confValue < minConf) { lowConf++; u += stride; continue }
                }
                // Spatial consistency: drop pixels sitting on a depth discontinuity,
                // which is where most stretched-out garbage geometry comes from.
                if (useEdge) {
                    var cut = false
                    if (u + stride < dw) {
                        val n = d[idx + stride].toInt() and 0xFFFF
                        if (n != 0 && abs(n - mm) > 40 + mm * 0.04f) cut = true
                    }
                    if (!cut && v + stride < dh) {
                        val n = d[idx + stride * dw].toInt() and 0xFFFF
                        if (n != 0 && abs(n - mm) > 40 + mm * 0.04f) cut = true
                    }
                    if (cut) { edgeCut++; u += stride; continue }
                }
                // Depth pixel to camera space. ARCore camera space is +X right, +Y up, -Z forward.
                val xc = (u + 0.5f - job.cx) * z / job.fx
                val yc = -(v + 0.5f - job.cy) * z / job.fy
                val zc = -z

                // A surface seen almost edge on is measured badly: the depth ray
                // travels a long way across the surface within one pixel, so the
                // sample could be anywhere along it. Weight by how square on it is,
                // and drop the worst offenders entirely.
                val incidence = incidence(d, job, u, v, stride, xc, yc, zc)
                if (incidence < 0.22f) { grazing++; u += stride; continue }

                valid++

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
                w *= incidence * incidence
                if (w > 8f) w = 8f
                if (w < 0.02f) w = 0.02f

                if (map.add(wx, wy, wz, r, g, b, w)) fresh++

                // Signed-distance fusion along the ray. Pixel normal from the depth
                // image by central differences, rotated into world space; it feeds the
                // point-to-plane aligner and down-weights nothing else.
                var wnx = 0f; var wny = 0f; var wnz = 1f
                if (u > 0 && u < dw - 1 && v > 0 && v < dh - 1) {
                    val zl = d[idx - 1].toInt() and 0xFFFF
                    val zr = d[idx + 1].toInt() and 0xFFFF
                    val zu = d[idx - dw].toInt() and 0xFFFF
                    val zd = d[idx + dw].toInt() and 0xFFFF
                    if (zl != 0 && zr != 0 && zu != 0 && zd != 0) {
                        // Unproject the four neighbours and take the cross product of
                        // the two finite-difference tangents: unambiguous, no sign
                        // juggling to get wrong.
                        val zlF = zl * 0.001f; val zrF = zr * 0.001f
                        val zuF = zu * 0.001f; val zdF = zd * 0.001f
                        val txx = (u + 1.5f - job.cx) * zrF / job.fx - (u - 0.5f - job.cx) * zlF / job.fx
                        val txy = -(v + 0.5f - job.cy) * (zrF - zlF) / job.fy
                        val txz = -(zrF - zlF)
                        val tyx = (u + 0.5f - job.cx) * (zdF - zuF) / job.fx
                        val tyy = -((v + 1.5f - job.cy) * zdF / job.fy - (v - 0.5f - job.cy) * zuF / job.fy)
                        val tyz = -(zdF - zuF)
                        var cnx = txy * tyz - txz * tyy
                        var cny = txz * tyx - txx * tyz
                        var cnz = txx * tyy - txy * tyx
                        // Face the camera (camera looks down -Z, so normal z > 0).
                        if (cnz < 0f) { cnx = -cnx; cny = -cny; cnz = -cnz }
                        val nl = kotlin.math.sqrt(cnx * cnx + cny * cny + cnz * cnz)
                        if (nl > 1e-9f) {
                            cnx /= nl; cny /= nl; cnz /= nl
                            wnx = m[0] * cnx + m[4] * cny + m[8] * cnz
                            wny = m[1] * cnx + m[5] * cny + m[9] * cnz
                            wnz = m[2] * cnx + m[6] * cny + m[10] * cnz
                        }
                    }
                }
                map.fuseRay(
                    m[12] - originX, m[13] - originY, m[14] - originZ,
                    wx, wy, wz, r, g, b, w, wnx, wny, wnz
                )
                u += stride
            }
            v += stride
        }

        collectTrainingView(job)

        lastSampled = sampled
        lastValid = valid
        rejZero = zero
        rejRange = outRange
        rejConf = lowConf
        rejEdge = edgeCut
        rejGrazing = grazing
        lastValidRatio = if (sampled > 0) valid.toFloat() / sampled else 0f
        lastNewRatio = if (valid > 0) fresh.toFloat() / valid else 0f
        integrated++
        relaxIfStarved(valid, lowConf, edgeCut, outRange)
    }

    /**
     * Keeps every few frames as a small photo with its camera pose, for later
     * photometric refinement. Sampling the depth image grid keeps the stored
     * intrinsics a simple rescale of the ones already used for unprojection.
     */
    private fun collectTrainingView(job: DepthJob) {
        if (!job.hasColor || !originSet) return
        colorFramesSeen++
        if (colorFramesSeen % 3 != 1) return
        synchronized(keyframeImages) {
            if (keyframeImages.size >= MAX_TRAINING_VIEWS) return
        }
        val dw = job.dw
        val dh = job.dh
        if (dw <= 0 || dh <= 0) return
        val targetW = TRAINING_VIEW_WIDTH
        val targetH = (targetW.toFloat() * dh / dw).toInt().coerceAtLeast(8)
        val rgb = ByteArray(targetW * targetH * 3)
        val region = if (job.colorRegionHeight > 0) job.colorRegionHeight else job.ch

        var ty = 0
        while (ty < targetH) {
            val v = ty * dh / targetH
            val cv = (job.colorMinY + v * region / dh).coerceIn(0, job.ch - 1)
            val uvRow = cv shr 1
            var tx = 0
            while (tx < targetW) {
                val u = tx * dw / targetW
                val cu = (u * job.cw / dw).coerceIn(0, job.cw - 1)
                val yi = cv * job.yRow + cu
                val ui = uvRow * job.uRow + (cu shr 1) * job.uPix
                val vi = uvRow * job.vRow + (cu shr 1) * job.vPix
                val at = (ty * targetW + tx) * 3
                if (yi < job.y.size && ui < job.u.size && vi < job.v.size) {
                    val yf = (job.y[yi].toInt() and 0xFF) / 255f
                    val uf = (job.u[ui].toInt() and 0xFF) * 0.872f / 255f - 0.436f
                    val vf = (job.v[vi].toInt() and 0xFF) * 1.230f / 255f - 0.615f
                    rgb[at] = ((yf + 1.13983f * vf).coerceIn(0f, 1f) * 255f).toInt().toByte()
                    rgb[at + 1] = ((yf - 0.39465f * uf - 0.58060f * vf).coerceIn(0f, 1f) * 255f).toInt().toByte()
                    rgb[at + 2] = ((yf + 2.03211f * uf).coerceIn(0f, 1f) * 255f).toInt().toByte()
                }
                tx++
            }
            ty++
        }

        val scaleX = targetW.toFloat() / dw
        val scaleY = targetH.toFloat() / dh
        val frame = KeyframeImage(
            targetW, targetH, rgb,
            job.fx * scaleX, job.fy * scaleY,
            job.cx * scaleX, job.cy * scaleY,
            KeyframeImage.viewFromCameraMatrix(job.cam, originX, originY, originZ)
        )
        synchronized(keyframeImages) {
            if (keyframeImages.size < MAX_TRAINING_VIEWS) keyframeImages.add(frame)
        }
    }

    /**
     * A capture that quietly produces nothing is useless, and there is no logcat on the
     * phone to explain it. So when frames keep coming back empty, loosen whichever
     * filter is doing the rejecting and say so in the HUD.
     */
    private fun relaxIfStarved(valid: Int, lowConf: Int, edgeCut: Int, outRange: Int) {
        if (valid >= 200) {
            starvedFrames = 0
            return
        }
        starvedFrames++
        if (starvedFrames < 3) return
        starvedFrames = 0
        when {
            confThreshold > 0 && lowConf > 0 -> {
                confThreshold = (confThreshold - 30).coerceAtLeast(0)
                Diag.note("Few points: confidence threshold lowered to $confThreshold")
            }
            edgeFilter && edgeCut > 0 -> {
                edgeFilter = false
                Diag.note("Few points: edge filter disabled")
            }
            maxRangeM < 8f && outRange > 0 -> {
                minRangeM = 0.1f
                maxRangeM = 8f
                Diag.note("Few points: depth range widened to 0.1-8 m")
            }
        }
    }

    private fun maybeBuildPreview() {
        val now = System.currentTimeMillis()
        val interval = if (batterySaver) 1600L else 700L
        if (now - lastPreviewMs < interval) return
        lastPreviewMs = now
        val n = synchronized(mapLock) { map.snapshot(previewArray, previewMax) }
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

    /**
     * Cosine of the angle between the surface and the view ray, from neighbouring
     * depth samples. Returns 1 for a surface square on to the camera.
     */
    private fun incidence(
        d: ShortArray, job: DepthJob, u: Int, v: Int, stride: Int,
        xc: Float, yc: Float, zc: Float
    ): Float {
        val dw = job.dw
        val dh = job.dh
        val ul = if (u - stride >= 0) u - stride else u
        val ur = if (u + stride < dw) u + stride else u
        val vu = if (v - stride >= 0) v - stride else v
        val vd = if (v + stride < dh) v + stride else v
        if (ul == ur || vu == vd) return 1f

        val zl = (d[v * dw + ul].toInt() and 0xFFFF) * 0.001f
        val zr = (d[v * dw + ur].toInt() and 0xFFFF) * 0.001f
        val zu = (d[vu * dw + u].toInt() and 0xFFFF) * 0.001f
        val zd = (d[vd * dw + u].toInt() and 0xFFFF) * 0.001f
        if (zl <= 0f || zr <= 0f || zu <= 0f || zd <= 0f) return 1f

        // Two tangent vectors across the surface, in camera space.
        val ax = (ur + 0.5f - job.cx) * zr / job.fx - (ul + 0.5f - job.cx) * zl / job.fx
        val ay = -(v + 0.5f - job.cy) * zr / job.fy + (v + 0.5f - job.cy) * zl / job.fy
        val az = -zr + zl
        val bx = (u + 0.5f - job.cx) * zd / job.fx - (u + 0.5f - job.cx) * zu / job.fx
        val by = -(vd + 0.5f - job.cy) * zd / job.fy + (vu + 0.5f - job.cy) * zu / job.fy
        val bz = -zd + zu

        var nx = ay * bz - az * by
        var ny = az * bx - ax * bz
        var nz = ax * by - ay * bx
        val nlen = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
        if (nlen < 1e-9f) return 1f
        nx /= nlen; ny /= nlen; nz /= nlen

        val rlen = kotlin.math.sqrt(xc * xc + yc * yc + zc * zc)
        if (rlen < 1e-9f) return 1f
        val cos = -(nx * xc + ny * yc + nz * zc) / rlen
        return abs(cos).coerceIn(0f, 1f)
    }

    companion object {
        // More and larger training views give the photometric refinement more to work
        // with. 60 frames at 160 px is about 4 MB in memory during a capture.
        const val MAX_TRAINING_VIEWS = 60
        const val TRAINING_VIEW_WIDTH = 160

        /** 5x5 Gaussian weights, sigma about 1.2 pixels. */
        private val SPATIAL = floatArrayOf(
            0.018f, 0.047f, 0.065f, 0.047f, 0.018f,
            0.047f, 0.120f, 0.166f, 0.120f, 0.047f,
            0.065f, 0.166f, 0.229f, 0.166f, 0.065f,
            0.047f, 0.120f, 0.166f, 0.120f, 0.047f,
            0.018f, 0.047f, 0.065f, 0.047f, 0.018f
        )
    }
}
