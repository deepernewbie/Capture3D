package com.vibeforge.capture3d

import android.opengl.Matrix
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Small maths helpers. All 4x4 matrices are column major, matching android.opengl.Matrix
 * and OpenGL ES, so element (row r, column c) lives at m[c * 4 + r].
 * Quaternions are stored as [x, y, z, w], the same order ARCore uses.
 */
object M {

    fun identity(): FloatArray {
        val m = FloatArray(16)
        Matrix.setIdentityM(m, 0)
        return m
    }

    fun identityInto(m: FloatArray) {
        java.util.Arrays.fill(m, 0f)
        m[0] = 1f; m[5] = 1f; m[10] = 1f; m[15] = 1f
    }

    /** out = a * b for column-major 4x4 matrices. Safe when out aliases a or b. */
    fun mul(a: FloatArray, b: FloatArray, out: FloatArray) {
        val t = mulScratch
        for (c in 0 until 4) {
            val b0 = b[c * 4]; val b1 = b[c * 4 + 1]; val b2 = b[c * 4 + 2]; val b3 = b[c * 4 + 3]
            t[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3
            t[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3
            t[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3
            t[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3
        }
        System.arraycopy(t, 0, out, 0, 16)
    }

    private val mulScratch = FloatArray(16)

    /** Rotation matrix (camera-to-world style) from a unit quaternion. */
    fun quatToMatrix(q: FloatArray, out: FloatArray) {
        val x = q[0]; val y = q[1]; val z = q[2]; val w = q[3]
        val xx = x * x; val yy = y * y; val zz = z * z
        out[0] = 1f - 2f * (yy + zz); out[1] = 2f * (x * y + z * w); out[2] = 2f * (x * z - y * w); out[3] = 0f
        out[4] = 2f * (x * y - z * w); out[5] = 1f - 2f * (xx + zz); out[6] = 2f * (y * z + x * w); out[7] = 0f
        out[8] = 2f * (x * z + y * w); out[9] = 2f * (y * z - x * w); out[10] = 1f - 2f * (xx + yy); out[11] = 0f
        out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f
    }

    /** Quaternion from the rotation part of a column-major matrix. */
    fun matrixToQuat(m: FloatArray, out: FloatArray) {
        val m00 = m[0]; val m10 = m[1]; val m20 = m[2]
        val m01 = m[4]; val m11 = m[5]; val m21 = m[6]
        val m02 = m[8]; val m12 = m[9]; val m22 = m[10]
        val trace = m00 + m11 + m22
        if (trace > 0f) {
            val s = sqrt(trace + 1f) * 2f
            out[3] = 0.25f * s
            out[0] = (m21 - m12) / s
            out[1] = (m02 - m20) / s
            out[2] = (m10 - m01) / s
        } else if (m00 > m11 && m00 > m22) {
            val s = sqrt(1f + m00 - m11 - m22) * 2f
            out[3] = (m21 - m12) / s
            out[0] = 0.25f * s
            out[1] = (m01 + m10) / s
            out[2] = (m02 + m20) / s
        } else if (m11 > m22) {
            val s = sqrt(1f + m11 - m00 - m22) * 2f
            out[3] = (m02 - m20) / s
            out[0] = (m01 + m10) / s
            out[1] = 0.25f * s
            out[2] = (m12 + m21) / s
        } else {
            val s = sqrt(1f + m22 - m00 - m11) * 2f
            out[3] = (m10 - m01) / s
            out[0] = (m02 + m20) / s
            out[1] = (m12 + m21) / s
            out[2] = 0.25f * s
        }
        normalizeQuat(out)
    }

    fun normalizeQuat(q: FloatArray) {
        val n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        if (n < 1e-8f) {
            q[0] = 0f; q[1] = 0f; q[2] = 0f; q[3] = 1f
            return
        }
        q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n
    }

    /** Spherical linear interpolation between two unit quaternions. */
    fun slerp(a: FloatArray, b: FloatArray, t: Float, out: FloatArray) {
        var dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        var bx = b[0]; var by = b[1]; var bz = b[2]; var bw = b[3]
        if (dot < 0f) {
            dot = -dot; bx = -bx; by = -by; bz = -bz; bw = -bw
        }
        if (dot > 0.9995f) {
            out[0] = a[0] + (bx - a[0]) * t
            out[1] = a[1] + (by - a[1]) * t
            out[2] = a[2] + (bz - a[2]) * t
            out[3] = a[3] + (bw - a[3]) * t
            normalizeQuat(out)
            return
        }
        val theta0 = acos(dot.coerceIn(-1f, 1f))
        val theta = theta0 * t
        val sinTheta0 = sin(theta0)
        val s0 = sin(theta0 - theta) / sinTheta0
        val s1 = sin(theta) / sinTheta0
        out[0] = a[0] * s0 + bx * s1
        out[1] = a[1] * s0 + by * s1
        out[2] = a[2] * s0 + bz * s1
        out[3] = a[3] * s0 + bw * s1
        normalizeQuat(out)
    }

    /** Angle in radians between two orientations. */
    fun quatAngle(a: FloatArray, b: FloatArray): Float {
        var dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        dot = abs(dot).coerceIn(-1f, 1f)
        return 2f * acos(dot)
    }

    /** Builds a camera-to-world matrix from a position and orientation. */
    fun poseToMatrix(px: Float, py: Float, pz: Float, q: FloatArray, out: FloatArray) {
        quatToMatrix(q, out)
        out[12] = px; out[13] = py; out[14] = pz; out[15] = 1f
    }

    /** View matrix from a camera position and orientation. */
    fun viewFromPose(px: Float, py: Float, pz: Float, q: FloatArray, out: FloatArray, scratch: FloatArray) {
        poseToMatrix(px, py, pz, q, scratch)
        if (!Matrix.invertM(out, 0, scratch, 0)) Matrix.setIdentityM(out, 0)
    }

    fun smoothstep(t: Float): Float {
        val c = t.coerceIn(0f, 1f)
        return c * c * (3f - 2f * c)
    }

    fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

    fun dist(ax: Float, ay: Float, az: Float, bx: Float, by: Float, bz: Float): Float {
        val dx = ax - bx; val dy = ay - by; val dz = az - bz
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    /** Direction the camera is looking, given yaw/pitch in radians. */
    fun orbitOffset(yaw: Float, pitch: Float, dist: Float, out: FloatArray) {
        out[0] = dist * cos(pitch) * sin(yaw)
        out[1] = dist * sin(pitch)
        out[2] = dist * cos(pitch) * cos(yaw)
    }
}
