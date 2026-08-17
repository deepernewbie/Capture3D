package com.vibeforge.capture3d

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * A set of anisotropic 3D Gaussians. Structure of arrays rather than objects, because
 * a room is hundreds of thousands of these and they get walked every frame.
 *
 * Rotation is a unit quaternion in x, y, z, w order. Scale is the standard deviation
 * along each local axis, in metres. Opacity is linear 0..1.
 */
class GaussianCloud(
    val count: Int,
    val pos: FloatArray,
    val scale: FloatArray,
    val rot: FloatArray,
    val color: FloatArray,
    val opacity: FloatArray
) {
    /**
     * The three principal axes scaled by their standard deviations, as 9 floats.
     * The renderer transports these instead of a covariance matrix, because GLSL ES
     * 1.00 has no transpose() and no mat3-from-mat4 constructor, but it can rotate
     * three vectors with the view matrix trivially.
     */
    fun axes(i: Int, out: FloatArray) {
        val qx = rot[i * 4]; val qy = rot[i * 4 + 1]; val qz = rot[i * 4 + 2]; val qw = rot[i * 4 + 3]
        val sx = scale[i * 3]; val sy = scale[i * 3 + 1]; val sz = scale[i * 3 + 2]
        val xx = qx * qx; val yy = qy * qy; val zz = qz * qz
        out[0] = (1f - 2f * (yy + zz)) * sx
        out[1] = (2f * (qx * qy + qz * qw)) * sx
        out[2] = (2f * (qx * qz - qy * qw)) * sx
        out[3] = (2f * (qx * qy - qz * qw)) * sy
        out[4] = (1f - 2f * (xx + zz)) * sy
        out[5] = (2f * (qy * qz + qx * qw)) * sy
        out[6] = (2f * (qx * qz + qy * qw)) * sz
        out[7] = (2f * (qy * qz - qx * qw)) * sz
        out[8] = (1f - 2f * (xx + yy)) * sz
    }

    /** Upper triangle of the world-space 3x3 covariance: xx, xy, xz, yy, yz, zz. */
    fun covariance(i: Int, out: FloatArray) {
        val qx = rot[i * 4]; val qy = rot[i * 4 + 1]; val qz = rot[i * 4 + 2]; val qw = rot[i * 4 + 3]
        val sx = scale[i * 3]; val sy = scale[i * 3 + 1]; val sz = scale[i * 3 + 2]

        // R from quaternion, column major columns r0, r1, r2.
        val xx = qx * qx; val yy = qy * qy; val zz = qz * qz
        val r00 = 1f - 2f * (yy + zz); val r01 = 2f * (qx * qy - qz * qw); val r02 = 2f * (qx * qz + qy * qw)
        val r10 = 2f * (qx * qy + qz * qw); val r11 = 1f - 2f * (xx + zz); val r12 = 2f * (qy * qz - qx * qw)
        val r20 = 2f * (qx * qz - qy * qw); val r21 = 2f * (qy * qz + qx * qw); val r22 = 1f - 2f * (xx + yy)

        // M = R * S, then covariance = M * M^T.
        val m00 = r00 * sx; val m01 = r01 * sy; val m02 = r02 * sz
        val m10 = r10 * sx; val m11 = r11 * sy; val m12 = r12 * sz
        val m20 = r20 * sx; val m21 = r21 * sy; val m22 = r22 * sz

        out[0] = m00 * m00 + m01 * m01 + m02 * m02
        out[1] = m00 * m10 + m01 * m11 + m02 * m12
        out[2] = m00 * m20 + m01 * m21 + m02 * m22
        out[3] = m10 * m10 + m11 * m11 + m12 * m12
        out[4] = m10 * m20 + m11 * m21 + m12 * m22
        out[5] = m20 * m20 + m21 * m21 + m22 * m22
    }
}

object Gaussians {

    const val SH_C0 = 0.28209479177387814f

    /**
     * Fits one Gaussian per surviving point from the local neighbourhood.
     *
     * The covariance of the neighbours describes the local surface: its two large
     * eigenvectors span the surface, the small one is the normal. Flattening that
     * third axis turns each Gaussian into a disc lying on the surface, which is what
     * makes splats read as a continuous skin rather than a cloud of blobs.
     *
     * This is depth initialisation with a geometric fit. It is not photometric
     * optimisation: that needs the original camera images as training views, which
     * this build does not retain.
     */
    fun build(
        points: PointData,
        spacing: Float,
        maxSplats: Int,
        sharpness: Float,
        log: (String) -> Unit
    ): GaussianCloud? {
        if (points.count < 50) {
            log("Not enough points")
            return null
        }
        val radius = spacing * 2.6f
        log("Indexing " + points.count + " points")
        val grid = PointGrid(points, radius)
        val supplied = points.normals

        val stride = if (points.count > maxSplats) (points.count + maxSplats - 1) / maxSplats else 1
        val estimated = (points.count + stride - 1) / stride

        val pos = FloatArray(estimated * 3)
        val scale = FloatArray(estimated * 3)
        val rot = FloatArray(estimated * 4)
        val color = FloatArray(estimated * 3)
        val opacity = FloatArray(estimated)

        val cov = DoubleArray(9)
        val eigenValues = DoubleArray(3)
        val eigenVectors = DoubleArray(9)
        val neighbours = IntArray(256)
        val quat = FloatArray(4)

        var written = 0
        var skipped = 0
        var i = 0
        var reported = 0
        while (i < points.count) {
            if (written >= estimated) break
            val found = grid.query(
                points.data[i * 6], points.data[i * 6 + 1], points.data[i * 6 + 2],
                radius, neighbours
            )
            // A point with almost nothing around it cannot describe a surface.
            if (found < 5) {
                skipped++
                i += stride
                continue
            }

            val selfX = points.data[i * 6]
            val selfY = points.data[i * 6 + 1]
            val selfZ = points.data[i * 6 + 2]

            var cx = 0.0; var cy = 0.0; var cz = 0.0
            var spacingSum = 0.0
            for (k in 0 until found) {
                val o = neighbours[k] * 6
                cx += points.data[o]; cy += points.data[o + 1]; cz += points.data[o + 2]
                val ex = points.data[o] - selfX
                val ey = points.data[o + 1] - selfY
                val ez = points.data[o + 2] - selfZ
                spacingSum += sqrt((ex * ex + ey * ey + ez * ez).toDouble())
            }
            val inv = 1.0 / found
            cx *= inv; cy *= inv; cz *= inv
            // Mean distance to the neighbours sets how big this splat should be.
            val meanDist = (spacingSum * inv).toFloat().coerceAtLeast(spacing * 0.2f)

            java.util.Arrays.fill(cov, 0.0)
            for (k in 0 until found) {
                val o = neighbours[k] * 6
                val dx = points.data[o] - cx
                val dy = points.data[o + 1] - cy
                val dz = points.data[o + 2] - cz
                cov[0] += dx * dx; cov[1] += dx * dy; cov[2] += dx * dz
                cov[4] += dy * dy; cov[5] += dy * dz
                cov[8] += dz * dz
            }
            for (k in 0 until 9) cov[k] *= inv
            cov[3] = cov[1]; cov[6] = cov[2]; cov[7] = cov[5]

            jacobiEigen(cov, eigenValues, eigenVectors)

            // Sizing from the eigenvalues directly makes discs as wide as the whole
            // neighbourhood, which smears texture. Sizing from the mean neighbour
            // distance makes them just overlap, which is what reads as a crisp surface.
            //
            // meanDist averages over a search ball, so it runs well above the true
            // point spacing; sharpness is the fraction of it a splat should span. At
            // sharpness 0.26 a splat's two sigma width lands near the point spacing,
            // which covers the surface with a little overlap and no smear.
            val base = (meanDist * sharpness).coerceIn(spacing * 0.12f, spacing * 0.9f)
            val ratio = if (eigenValues[0] > 1e-12) {
                sqrt(eigenValues[1] / eigenValues[0]).toFloat().coerceIn(0.45f, 1f)
            } else {
                1f
            }
            val s0 = base
            val s1 = base * ratio
            // Thickness follows the measured flatness of the patch, capped so a splat
            // is always a disc rather than a lozenge.
            val measuredThin = sqrt(maxOf(eigenValues[2], 1e-12)).toFloat()
            val s2 = minOf(measuredThin, base * 0.22f).coerceAtLeast(spacing * 0.03f)

            // Prefer the oriented multi-view normal when the cloud carries one: it is
            // averaged over every observation, so it beats a local fit of this patch.
            if (supplied != null) {
                frameFromNormal(
                    supplied[i * 3], supplied[i * 3 + 1], supplied[i * 3 + 2],
                    eigenVectors, quat
                )
            } else {
                matrixToQuaternion(eigenVectors, quat)
            }

            val at3 = written * 3
            pos[at3] = points.data[i * 6]
            pos[at3 + 1] = points.data[i * 6 + 1]
            pos[at3 + 2] = points.data[i * 6 + 2]
            scale[at3] = s0; scale[at3 + 1] = s1; scale[at3 + 2] = s2
            // The point's own colour, not the neighbourhood average: voxel fusion has
            // already averaged every observation of this spot, so averaging again only
            // throws away texture.
            color[at3] = points.data[i * 6 + 3]
            color[at3 + 1] = points.data[i * 6 + 4]
            color[at3 + 2] = points.data[i * 6 + 5]
            rot[written * 4] = quat[0]; rot[written * 4 + 1] = quat[1]
            rot[written * 4 + 2] = quat[2]; rot[written * 4 + 3] = quat[3]
            // Deliberately not saturated. Splats overlap several deep, and near opaque
            // discs let whichever few are in front hide everything behind them instead
            // of blending, which reads as smeared paint rather than surface.
            opacity[written] = (0.5f + 0.25f * ((found - 5) / 15f).coerceIn(0f, 1f))
            written++

            i += stride
            if (written - reported > 20000) {
                reported = written
                log("Fitted " + written + " splats")
            }
        }

        if (written == 0) {
            log("No splats could be fitted")
            return null
        }
        log("Fitted " + written + " splats, skipped " + skipped + " sparse points")
        return GaussianCloud(
            written,
            pos.copyOf(written * 3),
            scale.copyOf(written * 3),
            rot.copyOf(written * 4),
            color.copyOf(written * 3),
            opacity.copyOf(written)
        )
    }

    /**
     * Builds a rotation whose third axis is the supplied normal and whose first axis
     * follows the dominant in-plane direction, so anisotropic discs still line up with
     * the local structure.
     */
    fun frameFromNormal(nx: Float, ny: Float, nz: Float, eigenVectors: DoubleArray, out: FloatArray) {
        var n0 = nx; var n1 = ny; var n2 = nz
        val nlen = sqrt((n0 * n0 + n1 * n1 + n2 * n2).toDouble()).toFloat()
        if (nlen < 1e-6f) {
            matrixToQuaternion(eigenVectors, out)
            return
        }
        n0 /= nlen; n1 /= nlen; n2 /= nlen

        // Largest eigenvector, projected into the plane of the normal.
        var e0 = eigenVectors[0].toFloat()
        var e1 = eigenVectors[3].toFloat()
        var e2 = eigenVectors[6].toFloat()
        val dot = e0 * n0 + e1 * n1 + e2 * n2
        e0 -= dot * n0; e1 -= dot * n1; e2 -= dot * n2
        var elen = sqrt((e0 * e0 + e1 * e1 + e2 * e2).toDouble()).toFloat()
        if (elen < 1e-5f) {
            // Degenerate: pick any axis that is not parallel to the normal.
            if (Math.abs(n0) < 0.9f) {
                e0 = 1f - n0 * n0; e1 = -n0 * n1; e2 = -n0 * n2
            } else {
                e0 = -n1 * n0; e1 = 1f - n1 * n1; e2 = -n1 * n2
            }
            elen = sqrt((e0 * e0 + e1 * e1 + e2 * e2).toDouble()).toFloat()
            if (elen < 1e-6f) {
                out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 1f
                return
            }
        }
        e0 /= elen; e1 /= elen; e2 /= elen

        // Third axis completes a right handed frame.
        val f0 = n1 * e2 - n2 * e1
        val f1 = n2 * e0 - n0 * e2
        val f2 = n0 * e1 - n1 * e0

        val m = doubleArrayOf(
            e0.toDouble(), f0.toDouble(), n0.toDouble(),
            e1.toDouble(), f1.toDouble(), n1.toDouble(),
            e2.toDouble(), f2.toDouble(), n2.toDouble()
        )
        matrixToQuaternion(m, out)
    }

    /**
     * Cyclic Jacobi eigen decomposition of a symmetric 3x3 matrix.
     * Returns eigenvalues in descending order with matching eigenvector columns.
     */
    fun jacobiEigen(input: DoubleArray, values: DoubleArray, vectors: DoubleArray) {
        val a = input.copyOf()
        // vectors starts as identity, accumulating each rotation.
        java.util.Arrays.fill(vectors, 0.0)
        vectors[0] = 1.0; vectors[4] = 1.0; vectors[8] = 1.0

        for (sweep in 0 until 24) {
            val off = abs(a[1]) + abs(a[2]) + abs(a[5])
            if (off < 1e-12) break
            for (p in 0 until 2) {
                for (q in p + 1 until 3) {
                    val apq = a[p * 3 + q]
                    if (abs(apq) < 1e-15) continue
                    val app = a[p * 3 + p]
                    val aqq = a[q * 3 + q]
                    val theta = (aqq - app) / (2.0 * apq)
                    val t = if (theta >= 0) {
                        1.0 / (theta + sqrt(1.0 + theta * theta))
                    } else {
                        -1.0 / (-theta + sqrt(1.0 + theta * theta))
                    }
                    val c = 1.0 / sqrt(1.0 + t * t)
                    val s = t * c
                    for (k in 0 until 3) {
                        val akp = a[k * 3 + p]
                        val akq = a[k * 3 + q]
                        a[k * 3 + p] = c * akp - s * akq
                        a[k * 3 + q] = s * akp + c * akq
                    }
                    for (k in 0 until 3) {
                        val apk = a[p * 3 + k]
                        val aqk = a[q * 3 + k]
                        a[p * 3 + k] = c * apk - s * aqk
                        a[q * 3 + k] = s * apk + c * aqk
                    }
                    for (k in 0 until 3) {
                        val vkp = vectors[k * 3 + p]
                        val vkq = vectors[k * 3 + q]
                        vectors[k * 3 + p] = c * vkp - s * vkq
                        vectors[k * 3 + q] = s * vkp + c * vkq
                    }
                }
            }
        }
        values[0] = a[0]; values[1] = a[4]; values[2] = a[8]
        sortDescending(values, vectors)
    }

    private fun sortDescending(values: DoubleArray, vectors: DoubleArray) {
        for (i in 0 until 2) {
            var best = i
            for (j in i + 1 until 3) if (values[j] > values[best]) best = j
            if (best != i) {
                val tv = values[i]; values[i] = values[best]; values[best] = tv
                for (k in 0 until 3) {
                    val t = vectors[k * 3 + i]
                    vectors[k * 3 + i] = vectors[k * 3 + best]
                    vectors[k * 3 + best] = t
                }
            }
        }
    }

    /** Quaternion (x, y, z, w) from an eigenvector matrix whose columns are the axes. */
    fun matrixToQuaternion(vectors: DoubleArray, out: FloatArray) {
        var m00 = vectors[0]; var m01 = vectors[1]; var m02 = vectors[2]
        var m10 = vectors[3]; var m11 = vectors[4]; var m12 = vectors[5]
        var m20 = vectors[6]; var m21 = vectors[7]; var m22 = vectors[8]

        // A reflection is not a rotation, so flip the last axis if needed.
        val det = m00 * (m11 * m22 - m12 * m21) -
            m01 * (m10 * m22 - m12 * m20) +
            m02 * (m10 * m21 - m11 * m20)
        if (det < 0) {
            m02 = -m02; m12 = -m12; m22 = -m22
        }

        val trace = m00 + m11 + m22
        if (trace > 0) {
            val s = sqrt(trace + 1.0) * 2.0
            out[3] = (0.25 * s).toFloat()
            out[0] = ((m21 - m12) / s).toFloat()
            out[1] = ((m02 - m20) / s).toFloat()
            out[2] = ((m10 - m01) / s).toFloat()
        } else if (m00 > m11 && m00 > m22) {
            val s = sqrt(1.0 + m00 - m11 - m22) * 2.0
            out[3] = ((m21 - m12) / s).toFloat()
            out[0] = (0.25 * s).toFloat()
            out[1] = ((m01 + m10) / s).toFloat()
            out[2] = ((m02 + m20) / s).toFloat()
        } else if (m11 > m22) {
            val s = sqrt(1.0 + m11 - m00 - m22) * 2.0
            out[3] = ((m02 - m20) / s).toFloat()
            out[0] = ((m01 + m10) / s).toFloat()
            out[1] = (0.25 * s).toFloat()
            out[2] = ((m12 + m21) / s).toFloat()
        } else {
            val s = sqrt(1.0 + m22 - m00 - m11) * 2.0
            out[3] = ((m10 - m01) / s).toFloat()
            out[0] = ((m02 + m20) / s).toFloat()
            out[1] = ((m12 + m21) / s).toFloat()
            out[2] = (0.25 * s).toFloat()
        }
        val n = sqrt((out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).toDouble()).toFloat()
        if (n > 1e-8f) {
            out[0] /= n; out[1] /= n; out[2] /= n; out[3] /= n
        } else {
            out[0] = 0f; out[1] = 0f; out[2] = 0f; out[3] = 1f
        }
    }

    /**
     * The interchange format used by desktop 3D Gaussian splatting tools: scales are
     * stored as logarithms, opacity as a logit, colour as degree-zero spherical
     * harmonics, and the quaternion in w, x, y, z order.
     */
    fun writePly(target: java.io.File, cloud: GaussianCloud) {
        val out = java.io.BufferedOutputStream(java.io.FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            val header = StringBuilder()
            header.append("ply\nformat binary_little_endian 1.0\n")
            header.append("comment Created by Capture3D on device\n")
            header.append("element vertex ").append(cloud.count).append('\n')
            header.append("property float x\nproperty float y\nproperty float z\n")
            header.append("property float nx\nproperty float ny\nproperty float nz\n")
            header.append("property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n")
            header.append("property float opacity\n")
            header.append("property float scale_0\nproperty float scale_1\nproperty float scale_2\n")
            header.append("property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n")
            header.append("end_header\n")
            stream.write(header.toString().toByteArray(Charsets.US_ASCII))

            val chunk = 2048
            val buf = java.nio.ByteBuffer.allocate(chunk * 68).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < cloud.count) {
                buf.clear()
                val end = minOf(cloud.count, i + chunk)
                var j = i
                while (j < end) {
                    buf.putFloat(cloud.pos[j * 3]); buf.putFloat(cloud.pos[j * 3 + 1]); buf.putFloat(cloud.pos[j * 3 + 2])
                    buf.putFloat(0f); buf.putFloat(0f); buf.putFloat(0f)
                    buf.putFloat((cloud.color[j * 3] - 0.5f) / SH_C0)
                    buf.putFloat((cloud.color[j * 3 + 1] - 0.5f) / SH_C0)
                    buf.putFloat((cloud.color[j * 3 + 2] - 0.5f) / SH_C0)
                    buf.putFloat(logit(cloud.opacity[j]))
                    buf.putFloat(ln(maxOf(cloud.scale[j * 3], 1e-7f)))
                    buf.putFloat(ln(maxOf(cloud.scale[j * 3 + 1], 1e-7f)))
                    buf.putFloat(ln(maxOf(cloud.scale[j * 3 + 2], 1e-7f)))
                    // w first, matching the reference implementation.
                    buf.putFloat(cloud.rot[j * 4 + 3])
                    buf.putFloat(cloud.rot[j * 4])
                    buf.putFloat(cloud.rot[j * 4 + 1])
                    buf.putFloat(cloud.rot[j * 4 + 2])
                    j++
                }
                stream.write(buf.array(), 0, (end - i) * 68)
                i = end
            }
        }
    }

    private fun logit(p: Float): Float {
        val c = p.coerceIn(0.0001f, 0.9999f)
        return ln(c / (1f - c))
    }

    fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

}
