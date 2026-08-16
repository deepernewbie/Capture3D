package com.vibeforge.capture3d

import org.json.JSONObject

/** A bookmarked virtual camera viewpoint. */
class SavedPose {
    var name: String = "Pose"
    var px = 0f; var py = 0f; var pz = 0f
    var qx = 0f; var qy = 0f; var qz = 0f; var qw = 1f
    var fov = 55f
    var targetX = 0f; var targetY = 0f; var targetZ = 0f
    var dist = 4f
    var yaw = 0f
    var pitch = 0f
    var created: Long = 0
    var thumb: String = ""

    fun quat(): FloatArray = floatArrayOf(qx, qy, qz, qw)

    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("name", name)
        o.put("px", px.toDouble()); o.put("py", py.toDouble()); o.put("pz", pz.toDouble())
        o.put("qx", qx.toDouble()); o.put("qy", qy.toDouble())
        o.put("qz", qz.toDouble()); o.put("qw", qw.toDouble())
        o.put("fov", fov.toDouble())
        o.put("targetX", targetX.toDouble()); o.put("targetY", targetY.toDouble()); o.put("targetZ", targetZ.toDouble())
        o.put("dist", dist.toDouble())
        o.put("yaw", yaw.toDouble()); o.put("pitch", pitch.toDouble())
        o.put("created", created)
        o.put("thumb", thumb)
        return o
    }

    companion object {
        fun fromJson(o: JSONObject): SavedPose {
            val p = SavedPose()
            p.name = o.optString("name", "Pose")
            p.px = o.optDouble("px", 0.0).toFloat()
            p.py = o.optDouble("py", 0.0).toFloat()
            p.pz = o.optDouble("pz", 0.0).toFloat()
            p.qx = o.optDouble("qx", 0.0).toFloat()
            p.qy = o.optDouble("qy", 0.0).toFloat()
            p.qz = o.optDouble("qz", 0.0).toFloat()
            p.qw = o.optDouble("qw", 1.0).toFloat()
            p.fov = o.optDouble("fov", 55.0).toFloat()
            p.targetX = o.optDouble("targetX", 0.0).toFloat()
            p.targetY = o.optDouble("targetY", 0.0).toFloat()
            p.targetZ = o.optDouble("targetZ", 0.0).toFloat()
            p.dist = o.optDouble("dist", 4.0).toFloat()
            p.yaw = o.optDouble("yaw", 0.0).toFloat()
            p.pitch = o.optDouble("pitch", 0.0).toFloat()
            p.created = o.optLong("created", 0)
            p.thumb = o.optString("thumb", "")
            return p
        }
    }
}

/**
 * Plays a camera through a list of poses. Position and framing are interpolated
 * linearly or with a smoothstep ease; rotation always uses SLERP so the camera
 * never tumbles the long way round.
 */
class CameraPath {
    var poses: List<SavedPose> = emptyList()
    var segmentMs: Long = 2500
    var smooth = true
    var loop = false

    var playing = false
        private set
    private var startMs = 0L
    private var pausedElapsed = 0L

    private val qa = FloatArray(4)
    private val qb = FloatArray(4)
    val outQuat = FloatArray(4)
    var outX = 0f; var outY = 0f; var outZ = 0f
    var outFov = 55f
    var outTargetX = 0f; var outTargetY = 0f; var outTargetZ = 0f
    var outDist = 4f
    var outYaw = 0f; var outPitch = 0f

    fun totalMs(): Long {
        if (poses.size < 2) return 0
        val segments = if (loop) poses.size else poses.size - 1
        return segments * segmentMs
    }

    fun start(list: List<SavedPose>) {
        poses = list
        if (poses.size < 2) return
        playing = true
        pausedElapsed = 0
        startMs = System.currentTimeMillis()
    }

    fun pause() {
        if (!playing) return
        pausedElapsed = System.currentTimeMillis() - startMs
        playing = false
    }

    fun resume() {
        if (poses.size < 2) return
        playing = true
        startMs = System.currentTimeMillis() - pausedElapsed
    }

    fun stop() {
        playing = false
        pausedElapsed = 0
    }

    /** Advances the interpolation. Returns false when the path has finished. */
    fun update(): Boolean {
        if (!playing || poses.size < 2) return false
        val total = totalMs()
        if (total <= 0) return false
        var elapsed = System.currentTimeMillis() - startMs
        if (elapsed >= total) {
            if (loop) {
                startMs = System.currentTimeMillis()
                elapsed = 0
            } else {
                elapsed = total
                playing = false
                applySegment(poses.size - 2, 1f)
                return true
            }
        }
        val segIndex = (elapsed / segmentMs).toInt()
        val t = (elapsed % segmentMs).toFloat() / segmentMs.toFloat()
        applySegment(segIndex, t)
        return true
    }

    private fun applySegment(segIndexIn: Int, tIn: Float) {
        var segIndex = segIndexIn
        val maxSeg = if (loop) poses.size - 1 else poses.size - 2
        if (segIndex > maxSeg) segIndex = maxSeg
        if (segIndex < 0) segIndex = 0
        val a = poses[segIndex]
        val b = poses[(segIndex + 1) % poses.size]
        val t = if (smooth) M.smoothstep(tIn) else tIn.coerceIn(0f, 1f)

        outX = M.lerp(a.px, b.px, t)
        outY = M.lerp(a.py, b.py, t)
        outZ = M.lerp(a.pz, b.pz, t)
        outFov = M.lerp(a.fov, b.fov, t)
        outTargetX = M.lerp(a.targetX, b.targetX, t)
        outTargetY = M.lerp(a.targetY, b.targetY, t)
        outTargetZ = M.lerp(a.targetZ, b.targetZ, t)
        outDist = M.lerp(a.dist, b.dist, t)

        qa[0] = a.qx; qa[1] = a.qy; qa[2] = a.qz; qa[3] = a.qw
        qb[0] = b.qx; qb[1] = b.qy; qb[2] = b.qz; qb[3] = b.qw
        M.slerp(qa, qb, t, outQuat)

        // Yaw/pitch follow the shortest angular route so orbiting stays sane afterwards.
        outYaw = lerpAngle(a.yaw, b.yaw, t)
        outPitch = M.lerp(a.pitch, b.pitch, t)
    }

    private fun lerpAngle(a: Float, b: Float, t: Float): Float {
        var delta = b - a
        val twoPi = (Math.PI * 2).toFloat()
        while (delta > Math.PI) delta -= twoPi
        while (delta < -Math.PI) delta += twoPi
        return a + delta * t
    }
}
