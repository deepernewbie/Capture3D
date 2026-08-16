package com.vibeforge.capture3d

import android.opengl.Matrix
import kotlin.math.cos
import kotlin.math.sin

/**
 * The free virtual camera. Orbit mode is the everyday interaction model;
 * pose mode is used while a saved pose or a camera path drives the camera
 * directly from a position and quaternion.
 */
class ViewerCamera {

    var targetX = 0f
    var targetY = 0f
    var targetZ = 0f
    var dist = 4f
    var yaw = 0f
    var pitch = 0.35f
    var fov = 55f

    var poseMode = false
    var poseX = 0f
    var poseY = 0f
    var poseZ = 0f
    val poseQuat = floatArrayOf(0f, 0f, 0f, 1f)

    private val scratch = FloatArray(16)
    private val offset = FloatArray(3)
    private val model = FloatArray(16)
    private val viewTmp = FloatArray(16)

    fun clamp() {
        if (pitch > MAX_PITCH) pitch = MAX_PITCH
        if (pitch < -MAX_PITCH) pitch = -MAX_PITCH
        if (dist < 0.15f) dist = 0.15f
        if (dist > 400f) dist = 400f
        if (fov < 20f) fov = 20f
        if (fov > 100f) fov = 100f
    }

    fun eyeX(): Float {
        if (poseMode) return poseX
        M.orbitOffset(yaw, pitch, dist, offset)
        return targetX + offset[0]
    }

    fun eyeY(): Float {
        if (poseMode) return poseY
        M.orbitOffset(yaw, pitch, dist, offset)
        return targetY + offset[1]
    }

    fun eyeZ(): Float {
        if (poseMode) return poseZ
        M.orbitOffset(yaw, pitch, dist, offset)
        return targetZ + offset[2]
    }

    fun view(out: FloatArray) {
        if (poseMode) {
            M.viewFromPose(poseX, poseY, poseZ, poseQuat, out, scratch)
        } else {
            clamp()
            M.orbitOffset(yaw, pitch, dist, offset)
            Matrix.setLookAtM(
                out, 0,
                targetX + offset[0], targetY + offset[1], targetZ + offset[2],
                targetX, targetY, targetZ,
                0f, 1f, 0f
            )
        }
    }

    /** Position and orientation of the camera right now, whichever mode it is in. */
    fun readPose(outPos: FloatArray, outQuat: FloatArray) {
        if (poseMode) {
            outPos[0] = poseX; outPos[1] = poseY; outPos[2] = poseZ
            System.arraycopy(poseQuat, 0, outQuat, 0, 4)
            return
        }
        view(viewTmp)
        if (!Matrix.invertM(model, 0, viewTmp, 0)) Matrix.setIdentityM(model, 0)
        outPos[0] = model[12]; outPos[1] = model[13]; outPos[2] = model[14]
        M.matrixToQuat(model, outQuat)
    }

    /** Leaves pose mode, keeping the current viewpoint as the new orbit state. */
    fun syncOrbitFromPose() {
        if (!poseMode) return
        val fwd = FloatArray(3)
        M.quatToMatrix(poseQuat, scratch)
        // Camera looks down its local -Z.
        fwd[0] = -scratch[8]; fwd[1] = -scratch[9]; fwd[2] = -scratch[10]
        targetX = poseX + fwd[0] * dist
        targetY = poseY + fwd[1] * dist
        targetZ = poseZ + fwd[2] * dist
        yaw = Math.atan2((-fwd[0]).toDouble(), (-fwd[2]).toDouble()).toFloat()
        pitch = Math.asin(fwd[1].coerceIn(-1f, 1f).toDouble()).toFloat() * -1f
        poseMode = false
        clamp()
    }

    fun orbit(dx: Float, dy: Float) {
        poseMode = false
        yaw -= dx
        pitch += dy
        clamp()
    }

    fun zoom(factor: Float) {
        poseMode = false
        dist /= factor
        clamp()
    }

    /** Slides the pivot across the screen plane. */
    fun pan(dx: Float, dy: Float) {
        poseMode = false
        val rightX = cos(yaw)
        val rightZ = -sin(yaw)
        val upX = -sin(yaw) * sin(pitch)
        val upY = cos(pitch)
        val upZ = -cos(yaw) * sin(pitch)
        val scale = dist * 0.8f
        targetX += (-rightX * dx + upX * dy) * scale
        targetY += (upY * dy) * scale
        targetZ += (-rightZ * dx + upZ * dy) * scale
    }

    fun fly(forward: Float, right: Float, up: Float) {
        poseMode = false
        M.orbitOffset(yaw, pitch, 1f, offset)
        val fx = -offset[0]; val fy = -offset[1]; val fz = -offset[2]
        val rx = cos(yaw); val rz = -sin(yaw)
        targetX += fx * forward + rx * right
        targetY += fy * forward + up
        targetZ += fz * forward + rz * right
    }

    fun applyPose(p: SavedPose) {
        targetX = p.targetX; targetY = p.targetY; targetZ = p.targetZ
        dist = p.dist; yaw = p.yaw; pitch = p.pitch; fov = p.fov
        poseX = p.px; poseY = p.py; poseZ = p.pz
        poseQuat[0] = p.qx; poseQuat[1] = p.qy; poseQuat[2] = p.qz; poseQuat[3] = p.qw
        poseMode = false
        clamp()
    }

    fun frame(cx: Float, cy: Float, cz: Float, radius: Float) {
        poseMode = false
        targetX = cx; targetY = cy; targetZ = cz
        dist = radius * 2.2f
        clamp()
    }

    companion object {
        const val MAX_PITCH = 1.45f
    }
}
