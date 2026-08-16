package com.vibeforge.capture3d

/**
 * Alpha blending is order dependent, so splats have to be drawn far to near. Sorting
 * a few hundred thousand of them every frame would stall the GL thread, so this runs
 * on its own thread and publishes a finished order for the renderer to pick up.
 *
 * A counting sort over quantised depth is used rather than a comparison sort: it is
 * linear, allocation free after warm up, and the small quantisation error is
 * invisible because neighbouring splats at the same depth blend almost identically.
 */
class SplatSorter(private val cloud: GaussianCloud) {

    private val buckets = 8192
    private val histogram = IntArray(buckets)
    private val depths = FloatArray(cloud.count)
    private val bucketOf = IntArray(cloud.count)
    private val working = IntArray(cloud.count)

    private val lock = Object()
    private val requestedView = FloatArray(16)
    private var hasRequest = false
    private var running = false
    private var thread: Thread? = null

    @Volatile private var finished: IntArray? = null

    fun start() {
        if (running) return
        running = true
        val t = Thread({ loop() }, "splat-sort")
        t.priority = Thread.NORM_PRIORITY - 1
        thread = t
        t.start()
    }

    fun stop() {
        running = false
        synchronized(lock) { lock.notifyAll() }
        thread = null
    }

    /** Asks for a new ordering. Cheap to call; extra requests simply replace the pending one. */
    fun request(view: FloatArray) {
        synchronized(lock) {
            System.arraycopy(view, 0, requestedView, 0, 16)
            hasRequest = true
            lock.notifyAll()
        }
    }

    /** Returns a finished ordering once, or null if nothing new is ready. */
    fun take(): IntArray? {
        val f = finished ?: return null
        finished = null
        return f
    }

    private fun loop() {
        val view = FloatArray(16)
        while (running) {
            synchronized(lock) {
                while (running && !hasRequest) {
                    try {
                        lock.wait(200)
                    } catch (e: InterruptedException) {
                        return@synchronized
                    }
                }
                if (!running) return@synchronized
                System.arraycopy(requestedView, 0, view, 0, 16)
                hasRequest = false
            }
            if (!running) break
            try {
                finished = sort(view)
            } catch (t: Throwable) {
                Diag.note("Splat sort failed: " + (t.message ?: t.javaClass.simpleName))
            }
        }
    }

    private fun sort(view: FloatArray): IntArray {
        val n = cloud.count
        var min = Float.MAX_VALUE
        var max = -Float.MAX_VALUE
        var i = 0
        while (i < n) {
            val o = i * 3
            // Distance in front of the camera: the view matrix maps forward to -z.
            val d = -(view[2] * cloud.pos[o] + view[6] * cloud.pos[o + 1] +
                view[10] * cloud.pos[o + 2] + view[14])
            depths[i] = d
            if (d < min) min = d
            if (d > max) max = d
            i++
        }
        if (max <= min) max = min + 1f

        java.util.Arrays.fill(histogram, 0)
        val scale = (buckets - 1) / (max - min)
        i = 0
        while (i < n) {
            // Descending: the farthest splat lands in bucket 0 and is drawn first.
            var b = ((max - depths[i]) * scale).toInt()
            if (b < 0) b = 0
            if (b >= buckets) b = buckets - 1
            bucketOf[i] = b
            histogram[b]++
            i++
        }
        var running = 0
        var b = 0
        while (b < buckets) {
            val c = histogram[b]
            histogram[b] = running
            running += c
            b++
        }
        i = 0
        while (i < n) {
            working[histogram[bucketOf[i]]++] = i
            i++
        }
        return working.copyOf()
    }
}
