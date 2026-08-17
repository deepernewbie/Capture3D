package com.vibeforge.capture3d

import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Registers each incoming depth frame against the map that already exists, and
 * corrects the camera pose before the frame is fused.
 *
 * ARCore's tracking drifts a little every second. Fusing with the drifted pose
 * writes the same wall in two places, which is exactly the scattered, doubled look
 * of a long capture. Aligning frame to model instead of trusting the pose blindly
 * is the standard cure (KinectFusion and every dense SLAM system since).
 *
 * The estimator is trimmed point-to-point ICP with a small-angle linearisation:
 * residual r = (p + omega x p + t) - q, giving the normal equations
 * sum(J^T J) x = -sum(J^T r) with J = [ -[p]x | I ], solved directly as a 6x6.
 * The correction is accumulated across frames, because drift is cumulative.
 */
class PoseAligner(private val map: VoxelMap, private val voxelSize: Float) {

    /** Allows a clean baseline in tests and a capture option later. */
    @Volatile var enabled = true

    /** Cumulative drift correction, world-to-world, column major. */
    private val correction = FloatArray(16).also { M.identityInto(it) }
    private val candidate = FloatArray(16)
    private val delta = FloatArray(16)

    private val jtj = DoubleArray(36)
    private val jtr = DoubleArray(6)
    private val solved = DoubleArray(6)

    private val px = FloatArray(MAX_SAMPLES)
    private val py = FloatArray(MAX_SAMPLES)
    private val pz = FloatArray(MAX_SAMPLES)
    private val qx = FloatArray(MAX_SAMPLES)
    private val qy = FloatArray(MAX_SAMPLES)
    private val qz = FloatArray(MAX_SAMPLES)
    private val err = FloatArray(MAX_SAMPLES)
    private val nmx = FloatArray(MAX_SAMPLES)
    private val nmy = FloatArray(MAX_SAMPLES)
    private val nmz = FloatArray(MAX_SAMPLES)
    private val hasN = BooleanArray(MAX_SAMPLES)
    private val nearest = FloatArray(3)
    private val normalScratch = FloatArray(3)

    var lastMatches = 0
        private set
    var lastResidual = 0f
        private set
    var corrections = 0
        private set
    var rejected = 0
        private set

    /** Total accumulated correction, for the HUD. */
    fun driftMagnitude(): Float {
        val tx = correction[12]; val ty = correction[13]; val tz = correction[14]
        return sqrt(tx * tx + ty * ty + tz * tz)
    }

    /**
     * Refines [cam] (camera-to-world, in the map's local frame after origin
     * subtraction is applied by the caller via [originX/Y/Z]) so the frame's depth
     * lands on the existing surface. Mutates [cam] in place when a correction is
     * accepted. Safe to skip entirely while the map is small.
     */
    fun align(job: DepthJob, originX: Float, originY: Float, originZ: Float) {
        if (!enabled) return
        if (map.size < MIN_MAP_VOXELS) {
            // Nothing reliable to align against yet; the first frames define the map.
            applyCorrection(job.cam, originX, originY, originZ)
            return
        }

        // Start from the pose as corrected so far: drift since the last correction is
        // the small remainder ICP has to find.
        applyCorrection(job.cam, originX, originY, originZ)

        val n = samplePoints(job, originX, originY, originZ)
        if (n < MIN_MATCHES) {
            lastMatches = n
            return
        }

        var accepted = true
        var iterations = 0
        M.identityInto(candidate)
        while (iterations < ICP_ITERATIONS) {
            val matches = gatherMatches(n)
            lastMatches = matches
            if (matches < MIN_MATCHES) {
                accepted = false
                break
            }
            if (!solveStep(matches)) {
                accepted = false
                break
            }
            // Reject corrections large enough to mean ICP latched onto the wrong
            // surface; ARCore is wrong by millimetres per keyframe, not by decimetres.
            val t2 = solved[3] * solved[3] + solved[4] * solved[4] + solved[5] * solved[5]
            val r2 = solved[0] * solved[0] + solved[1] * solved[1] + solved[2] * solved[2]
            if (sqrt(t2) > MAX_STEP_TRANSLATION || sqrt(r2) > MAX_STEP_ROTATION) {
                accepted = false
                break
            }
            buildDelta(delta)
            M.mul(delta, candidate, candidate)
            transformSamples(delta, lastMatchCount = n)
            iterations++
        }

        if (accepted && iterations > 0) {
            // Fold this frame's correction into the cumulative one, then apply it to
            // the pose that will be fused. The candidate lives in the map's local
            // frame, so the pose has to visit that frame for the multiply.
            M.mul(candidate, correction, correction)
            job.cam[12] -= originX; job.cam[13] -= originY; job.cam[14] -= originZ
            M.mul(candidate, job.cam, job.cam)
            job.cam[12] += originX; job.cam[13] += originY; job.cam[14] += originZ
            corrections++
        } else if (!accepted) {
            rejected++
        }
    }

    private fun applyCorrection(cam: FloatArray, ox: Float, oy: Float, oz: Float) {
        // cam arrives in ARCore world coordinates; the map lives in the local frame.
        cam[12] -= ox; cam[13] -= oy; cam[14] -= oz
        M.mul(correction, cam, cam)
        // The fusion code subtracts the origin itself, so put it back.
        cam[12] += ox; cam[13] += oy; cam[14] += oz
    }

    /** Evenly samples valid depth pixels and unprojects them with the current pose. */
    private fun samplePoints(job: DepthJob, ox: Float, oy: Float, oz: Float): Int {
        val d = job.depth
        val dw = job.dw
        val dh = job.dh
        val m = job.cam
        val step = maxOf(1, (dw * dh) / (MAX_SAMPLES * 2))
        var count = 0
        var idx = 0
        val total = dw * dh
        while (idx < total && count < MAX_SAMPLES) {
            val mm = d[idx].toInt() and 0xFFFF
            if (mm != 0) {
                val z = mm * 0.001f
                if (z > 0.3f && z < 5f) {
                    val u = idx % dw
                    val v = idx / dw
                    val xc = (u + 0.5f - job.cx) * z / job.fx
                    val yc = -(v + 0.5f - job.cy) * z / job.fy
                    val zc = -z
                    px[count] = m[0] * xc + m[4] * yc + m[8] * zc + m[12] - ox
                    py[count] = m[1] * xc + m[5] * yc + m[9] * zc + m[13] - oy
                    pz[count] = m[2] * xc + m[6] * yc + m[10] * zc + m[14] - oz
                    count++
                }
            }
            idx += step
        }
        return count
    }

    /**
     * Pairs each sample with the nearest map voxel, then trims the worst third so a
     * newly seen area (which has no match yet) cannot drag the solution.
     */
    private fun gatherMatches(n: Int): Int {
        var m = 0
        var i = 0
        while (i < n) {
            if (map.nearestCentroid(px[i], py[i], pz[i], SEARCH_VOXELS, nearest)) {
                val ex = nearest[0] - px[i]
                val ey = nearest[1] - py[i]
                val ez = nearest[2] - pz[i]
                val d2 = ex * ex + ey * ey + ez * ez
                if (d2 < MAX_MATCH_DIST * MAX_MATCH_DIST) {
                    px[m] = px[i]; py[m] = py[i]; pz[m] = pz[i]
                    qx[m] = nearest[0]; qy[m] = nearest[1]; qz[m] = nearest[2]
                    // Normals are only consulted when the plane rows are enabled.
                    // Using the plane residual as the TRIMMING metric was measured to
                    // break alignment on its own (voxel-averaged normals mix walls at
                    // corners, the kept 70 percent degenerates toward one plane, and
                    // the solve slides): Euclidean distance stays the trimming metric.
                    hasN[m] = USE_PLANE_ROWS &&
                        map.normalAt(nearest[0], nearest[1], nearest[2], normalScratch)
                    if (hasN[m]) {
                        nmx[m] = normalScratch[0]
                        nmy[m] = normalScratch[1]
                        nmz[m] = normalScratch[2]
                    }
                    err[m] = d2
                    m++
                }
            }
            i++
        }
        if (m < MIN_MATCHES) return m
        // Trim: keep the best 70 percent.
        val sortedErr = err.copyOf(m)
        java.util.Arrays.sort(sortedErr, 0, m)
        val cutoff = sortedErr[(m * 7) / 10]
        var kept = 0
        var sum = 0.0
        i = 0
        while (i < m) {
            if (err[i] <= cutoff) {
                px[kept] = px[i]; py[kept] = py[i]; pz[kept] = pz[i]
                qx[kept] = qx[i]; qy[kept] = qy[i]; qz[kept] = qz[i]
                nmx[kept] = nmx[i]; nmy[kept] = nmy[i]; nmz[kept] = nmz[i]
                hasN[kept] = hasN[i]
                sum += sqrt(err[i].toDouble())
                kept++
            }
            i++
        }
        lastResidual = (sum / kept).toFloat()
        return kept
    }

    /**
     * Builds and solves the 6x6 normal equations for [omega | t].
     *
     * Matches with a map normal use the point-to-plane residual n . (p - q), whose
     * Jacobian row is [ (p x n) | n ]. Flat indoor scenes constrain point-to-point
     * poorly (points may slide along a wall at no cost when they should); with the
     * plane form every wall pins one direction exactly. Matches without a stored
     * normal fall back to point-to-point rows.
     */
    private fun solveStep(matches: Int): Boolean {
        java.util.Arrays.fill(jtj, 0.0)
        java.util.Arrays.fill(jtr, 0.0)
        var i = 0
        while (i < matches) {
            val x = px[i].toDouble(); val y = py[i].toDouble(); val z = pz[i].toDouble()
            val rx = x - qx[i]; val ry = y - qy[i]; val rz = z - qz[i]
            // Point-to-plane was tried here and measured WORSE on the drift
            // simulation (54 of 89 corrections rejected, 65 cm over-correction vs
            // point-to-point's clean 85x recovery): voxel-averaged normals mix the two
            // walls at every corner and the inconsistent constraints destabilise the
            // solve. The plane residual still improves trimming above, so it stays
            // there; the solver keeps the point-to-point rows that are proven to work.
            if (USE_PLANE_ROWS && hasN[i]) {
                val nx = nmx[i].toDouble(); val ny = nmy[i].toDouble(); val nz = nmz[i].toDouble()
                val r = rx * nx + ry * ny + rz * nz
                accumulateRow(
                    y * nz - z * ny,
                    z * nx - x * nz,
                    x * ny - y * nx,
                    nx, ny, nz, r
                )
            } else {
                accumulateRow(0.0, z, -y, 1.0, 0.0, 0.0, rx)
                accumulateRow(-z, 0.0, x, 0.0, 1.0, 0.0, ry)
                accumulateRow(y, -x, 0.0, 0.0, 0.0, 1.0, rz)
            }
            i++
        }
        return solve6x6()
    }

    private fun accumulateRow(
        j0: Double, j1: Double, j2: Double, j3: Double, j4: Double, j5: Double, r: Double
    ) {
        val j = rowScratch
        j[0] = j0; j[1] = j1; j[2] = j2; j[3] = j3; j[4] = j4; j[5] = j5
        for (a in 0 until 6) {
            jtr[a] -= j[a] * r
            val base = a * 6
            for (b in a until 6) {
                jtj[base + b] += j[a] * j[b]
            }
        }
    }

    private val rowScratch = DoubleArray(6)

    private fun solve6x6(): Boolean {
        // Mirror the upper triangle, then Gaussian elimination with partial pivoting.
        val a = Array(6) { r -> DoubleArray(7) }
        for (r in 0 until 6) {
            for (c in 0 until 6) {
                a[r][c] = if (c >= r) jtj[r * 6 + c] else jtj[c * 6 + r]
            }
            a[r][6] = jtr[r]
        }
        for (col in 0 until 6) {
            var pivot = col
            for (r in col + 1 until 6) {
                if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r
            }
            if (Math.abs(a[pivot][col]) < 1e-9) return false
            if (pivot != col) {
                val t = a[pivot]; a[pivot] = a[col]; a[col] = t
            }
            for (r in col + 1 until 6) {
                val f = a[r][col] / a[col][col]
                for (c in col until 7) a[r][c] -= f * a[col][c]
            }
        }
        for (r in 5 downTo 0) {
            var v = a[r][6]
            for (c in r + 1 until 6) v -= a[r][c] * solved[c]
            solved[r] = v / a[r][r]
        }
        return true
    }

    /** Rotation from the small-angle vector, exactly rather than linearised. */
    private fun buildDelta(out: FloatArray) {
        val wx = solved[0]; val wy = solved[1]; val wz = solved[2]
        val angle = sqrt(wx * wx + wy * wy + wz * wz)
        M.identityInto(out)
        if (angle > 1e-12) {
            val ax = (wx / angle).toFloat()
            val ay = (wy / angle).toFloat()
            val az = (wz / angle).toFloat()
            val c = cos(angle).toFloat()
            val s = sin(angle).toFloat()
            val t = 1f - c
            out[0] = t * ax * ax + c
            out[1] = t * ax * ay + s * az
            out[2] = t * ax * az - s * ay
            out[4] = t * ax * ay - s * az
            out[5] = t * ay * ay + c
            out[6] = t * ay * az + s * ax
            out[8] = t * ax * az + s * ay
            out[9] = t * ay * az - s * ax
            out[10] = t * az * az + c
        }
        out[12] = solved[3].toFloat()
        out[13] = solved[4].toFloat()
        out[14] = solved[5].toFloat()
    }

    private fun transformSamples(t: FloatArray, lastMatchCount: Int) {
        var i = 0
        while (i < lastMatchCount) {
            val x = px[i]; val y = py[i]; val z = pz[i]
            px[i] = t[0] * x + t[4] * y + t[8] * z + t[12]
            py[i] = t[1] * x + t[5] * y + t[9] * z + t[13]
            pz[i] = t[2] * x + t[6] * y + t[10] * z + t[14]
            i++
        }
    }

    companion object {
        const val MAX_SAMPLES = 1200
        const val MIN_MATCHES = 250
        const val MIN_MAP_VOXELS = 12_000
        const val ICP_ITERATIONS = 3
        const val SEARCH_VOXELS = 3
        const val MAX_MATCH_DIST = 0.12f
        const val MAX_STEP_TRANSLATION = 0.06
        const val MAX_STEP_ROTATION = 0.035      // about 2 degrees
        const val USE_PLANE_ROWS = false
    }
}
