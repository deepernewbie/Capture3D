package com.vibeforge.capture3d

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Optimises splat colour and opacity so the rendered views match the photographs
 * taken during the capture.
 *
 * Geometry is held fixed. Moving, splitting and cloning Gaussians is what makes
 * desktop 3DGS training slow and memory hungry, and doing it on a phone against a
 * few dozen small frames would overfit badly. Colour and opacity are where the
 * visible gain is anyway: fused voxel colour averages every observation equally,
 * including glancing and badly exposed ones, while this weights each Gaussian by
 * how much it actually contributes to each pixel it is seen in.
 *
 * The rasteriser is the same projection the shader uses, so what is optimised here
 * is what gets drawn on screen.
 */
object SplatRefiner {

    class Result(
        val iterations: Int,
        val startLoss: Float,
        val endLoss: Float,
        val frames: Int,
        val pixels: Long
    )

    private const val MIN_TRANSMITTANCE = 0.0035f

    /**
     * Runs Adam on per-splat colour and opacity. Returns null if there is nothing
     * usable to train against.
     */
    fun refine(
        cloud: GaussianCloud,
        frames: List<KeyframeImage>,
        iterations: Int,
        log: (String) -> Unit
    ): Result? {
        if (frames.isEmpty()) {
            log("No stored photos to refine against")
            return null
        }
        val n = cloud.count
        if (n == 0) return null

        // Depth order per view never changes, because geometry is fixed.
        log("Ordering " + frames.size + " views")
        val orders = ArrayList<IntArray>(frames.size)
        for (f in frames) orders.add(depthOrder(cloud, f))

        val opacityLogit = FloatArray(n)
        for (i in 0 until n) opacityLogit[i] = logit(cloud.opacity[i])

        val gradColor = FloatArray(n * 3)
        val gradOpacity = FloatArray(n)
        val gradScale = FloatArray(n)
        // Splat size is optimised as a multiplier on the fitted scale, so the shape and
        // orientation from the geometric fit are preserved while the photos decide how
        // wide each splat should actually be. This is what removes residual blur.
        val baseScale = cloud.scale.copyOf()
        val scaleLog = FloatArray(n)
        val scaleMul = FloatArray(n) { 1f }
        val mScale = FloatArray(n)
        val vScale = FloatArray(n)
        val mColor = FloatArray(n * 3)
        val vColor = FloatArray(n * 3)
        val mOpacity = FloatArray(n)
        val vOpacity = FloatArray(n)

        var startLoss = 0f
        var lastLoss = 0f
        var totalPixels = 0L

        for (iter in 1..iterations) {
            java.util.Arrays.fill(gradColor, 0f)
            java.util.Arrays.fill(gradOpacity, 0f)
            java.util.Arrays.fill(gradScale, 0f)
            var lossSum = 0.0
            var lossPixels = 0L

            for (fi in frames.indices) {
                val frame = frames[fi]
                val stats = accumulate(
                    cloud, frame, orders[fi], gradColor, gradOpacity, gradScale, scaleMul
                )
                lossSum += stats[0].toDouble()
                lossPixels += stats[1].toLong()
            }
            if (lossPixels == 0L) {
                log("The splats do not cover any stored view")
                return null
            }
            totalPixels = lossPixels
            val loss = (lossSum / lossPixels).toFloat()
            if (iter == 1) startLoss = loss
            lastLoss = loss

            adamStep(
                cloud, opacityLogit, gradColor, gradOpacity, mColor, vColor,
                mOpacity, vOpacity, iter
            )
            scaleStep(cloud, baseScale, scaleLog, scaleMul, gradScale, mScale, vScale, iter)
            log("Pass " + iter + " of " + iterations + ", error " + String.format("%.5f", loss))
        }

        return Result(iterations, startLoss, lastLoss, frames.size, totalPixels)
    }

    /** Front to back ordering of the splats as seen from one view. */
    private fun depthOrder(cloud: GaussianCloud, frame: KeyframeImage): IntArray {
        val n = cloud.count
        val depth = FloatArray(n)
        val view = frame.view
        var i = 0
        while (i < n) {
            val o = i * 3
            depth[i] = -(view[2] * cloud.pos[o] + view[6] * cloud.pos[o + 1] +
                view[10] * cloud.pos[o + 2] + view[14])
            i++
        }
        val order = IntArray(n) { it }
        val boxed = order.toTypedArray()
        java.util.Arrays.sort(boxed) { a, b -> depth[a].compareTo(depth[b]) }
        for (k in 0 until n) order[k] = boxed[k]
        return order
    }

    /**
     * One view: renders front to back, then walks the same order again to attribute
     * the pixel error back to each splat. Returns the summed loss and pixel count.
     */
    private fun accumulate(
        cloud: GaussianCloud,
        frame: KeyframeImage,
        order: IntArray,
        gradColor: FloatArray,
        gradOpacity: FloatArray,
        gradScale: FloatArray,
        scaleMul: FloatArray
    ): FloatArray {
        val w = frame.width
        val h = frame.height
        val pixels = w * h
        val accumR = FloatArray(pixels)
        val accumG = FloatArray(pixels)
        val accumB = FloatArray(pixels)
        val trans = FloatArray(pixels) { 1f }

        // Forward pass.
        forward(cloud, frame, order, accumR, accumG, accumB, trans)

        // Photometric error, ignoring pixels the splats barely cover: an empty sky
        // should not push nearby splats to grow and swallow it.
        val dR = FloatArray(pixels)
        val dG = FloatArray(pixels)
        val dB = FloatArray(pixels)
        var loss = 0f
        var counted = 0
        var p = 0
        while (p < pixels) {
            if (trans[p] < 0.7f) {
                val tr = (frame.rgb[p * 3].toInt() and 0xFF) / 255f
                val tg = (frame.rgb[p * 3 + 1].toInt() and 0xFF) / 255f
                val tb = (frame.rgb[p * 3 + 2].toInt() and 0xFF) / 255f
                val er = accumR[p] - tr
                val eg = accumG[p] - tg
                val eb = accumB[p] - tb
                loss += (er * er + eg * eg + eb * eb) / 3f
                dR[p] = 2f * er
                dG[p] = 2f * eg
                dB[p] = 2f * eb
                counted++
            }
            p++
        }
        if (counted == 0) return floatArrayOf(0f, 0f)

        val scale = 1f / (3f * counted)
        p = 0
        while (p < pixels) {
            dR[p] *= scale; dG[p] *= scale; dB[p] *= scale
            p++
        }

        // Backward attribution walks the same order again, using the final colours
        // from the forward pass to recover what sits behind each splat.
        gradientPass(
            cloud, frame, order, accumR, accumG, accumB, dR, dG, dB,
            gradColor, gradOpacity, gradScale, scaleMul
        )

        return floatArrayOf(loss, counted.toFloat())
    }

    /** Composites the splats into the accumulation buffers, front to back. */
    private fun forward(
        cloud: GaussianCloud,
        frame: KeyframeImage,
        order: IntArray,
        accumR: FloatArray,
        accumG: FloatArray,
        accumB: FloatArray,
        trans: FloatArray
    ) {
        java.util.Arrays.fill(accumR, 0f)
        java.util.Arrays.fill(accumG, 0f)
        java.util.Arrays.fill(accumB, 0f)
        java.util.Arrays.fill(trans, 1f)

        val w = frame.width
        val h = frame.height
        val proj = FloatArray(6)
        for (k in order.indices) {
            val i = order[k]
            if (!project(cloud, frame, i, proj)) continue
            val cx = proj[0]; val cy = proj[1]
            val radius = proj[2]
            val ca = proj[3]; val cb = proj[4]; val cc = proj[5]
            val minX = maxOf(0, (cx - radius).toInt())
            val maxX = minOf(w - 1, (cx + radius).toInt())
            val minY = maxOf(0, (cy - radius).toInt())
            val maxY = minOf(h - 1, (cy + radius).toInt())
            if (minX > maxX || minY > maxY) continue
            val opacity = cloud.opacity[i]
            val r = cloud.color[i * 3]
            val g = cloud.color[i * 3 + 1]
            val b = cloud.color[i * 3 + 2]
            var py = minY
            while (py <= maxY) {
                val rowBase = py * w
                val dy = py - cy
                var px = minX
                while (px <= maxX) {
                    val idx = rowBase + px
                    val t = trans[idx]
                    if (t > MIN_TRANSMITTANCE) {
                        val dx = px - cx
                        val power = -0.5f * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                        if (power <= 0f) {
                            val alpha = opacity * exp(power)
                            if (alpha > 0.004f) {
                                val weight = t * alpha
                                accumR[idx] += weight * r
                                accumG[idx] += weight * g
                                accumB[idx] += weight * b
                                trans[idx] = t * (1f - alpha)
                            }
                        }
                    }
                    px++
                }
                py++
            }
        }
    }

    /**
     * Walks the same front to back order accumulating gradients. The colour gradient
     * is simply the compositing weight. The opacity gradient needs the colour behind
     * each splat, which is recovered from the final colour minus what was in front.
     */
    private fun gradientPass(
        cloud: GaussianCloud,
        frame: KeyframeImage,
        order: IntArray,
        finalR: FloatArray,
        finalG: FloatArray,
        finalB: FloatArray,
        dR: FloatArray,
        dG: FloatArray,
        dB: FloatArray,
        gradColor: FloatArray,
        gradOpacity: FloatArray,
        gradScale: FloatArray,
        scaleMul: FloatArray
    ) {
        val w = frame.width
        val h = frame.height
        val pixels = w * h
        val runR = FloatArray(pixels)
        val runG = FloatArray(pixels)
        val runB = FloatArray(pixels)
        val trans = FloatArray(pixels) { 1f }
        val proj = FloatArray(6)

        for (k in order.indices) {
            val i = order[k]
            if (!project(cloud, frame, i, proj)) continue
            val cx = proj[0]; val cy = proj[1]
            val radius = proj[2]
            val ca = proj[3]; val cb = proj[4]; val cc = proj[5]
            val minX = maxOf(0, (cx - radius).toInt())
            val maxX = minOf(w - 1, (cx + radius).toInt())
            val minY = maxOf(0, (cy - radius).toInt())
            val maxY = minOf(h - 1, (cy + radius).toInt())
            if (minX > maxX || minY > maxY) continue

            val opacity = cloud.opacity[i]
            val r = cloud.color[i * 3]
            val g = cloud.color[i * 3 + 1]
            val b = cloud.color[i * 3 + 2]
            var gr = 0f; var gg = 0f; var gb = 0f
            var go = 0f
            var gs = 0f
            val scaleFactor = scaleMul[i]

            var py = minY
            while (py <= maxY) {
                val rowBase = py * w
                val dy = py - cy
                var px = minX
                while (px <= maxX) {
                    val idx = rowBase + px
                    val t = trans[idx]
                    if (t > MIN_TRANSMITTANCE) {
                        val dx = px - cx
                        val power = -0.5f * (ca * dx * dx + cc * dy * dy) - cb * dx * dy
                        if (power <= 0f) {
                            val falloff = exp(power)
                            val alpha = opacity * falloff
                            if (alpha > 0.004f) {
                                val weight = t * alpha
                                gr += weight * dR[idx]
                                gg += weight * dG[idx]
                                gb += weight * dB[idx]

                                // Colour still to come behind this splat.
                                val remain = t * (1f - alpha)
                                if (remain > 1e-5f) {
                                    val behindR = (finalR[idx] - runR[idx] - weight * r) / remain
                                    val behindG = (finalG[idx] - runG[idx] - weight * g) / remain
                                    val behindB = (finalB[idx] - runB[idx] - weight * b) / remain
                                    val shared = t * (
                                        (r - behindR) * dR[idx] +
                                        (g - behindG) * dG[idx] +
                                        (b - behindB) * dB[idx]
                                        )
                                    go += falloff * shared

                                    // Sensitivity to an isotropic scale factor s.
                                    // With cov2d = s^2 C + 0.3 I and q = conic * d,
                                    // d(power)/ds = (-2 power - 0.3 |q|^2) / s, using
                                    // q' cov2d q = d' conic d = -2 power.
                                    val qx = ca * dx + cb * dy
                                    val qy = cb * dx + cc * dy
                                    val dPower = (-2f * power - 0.3f * (qx * qx + qy * qy)) / scaleFactor
                                    gs += alpha * dPower * shared
                                }

                                runR[idx] += weight * r
                                runG[idx] += weight * g
                                runB[idx] += weight * b
                                trans[idx] = remain
                            }
                        }
                    }
                    px++
                }
                py++
            }
            gradColor[i * 3] += gr
            gradColor[i * 3 + 1] += gg
            gradColor[i * 3 + 2] += gb
            gradOpacity[i] += go
            gradScale[i] += gs
        }
    }

    /**
     * Projects one splat: centre in pixels, a three sigma radius, and the conic used
     * to evaluate the 2D Gaussian. Mirrors the vertex shader exactly.
     */
    private fun project(
        cloud: GaussianCloud, frame: KeyframeImage, i: Int, out: FloatArray
    ): Boolean {
        val view = frame.view
        val x = cloud.pos[i * 3]
        val y = cloud.pos[i * 3 + 1]
        val z = cloud.pos[i * 3 + 2]
        val camX = view[0] * x + view[4] * y + view[8] * z + view[12]
        val camY = view[1] * x + view[5] * y + view[9] * z + view[13]
        val camZ = view[2] * x + view[6] * y + view[10] * z + view[14]
        if (camZ > -0.05f) return false
        val tz = -camZ

        val axes = FloatArray(9)
        cloud.axes(i, axes)
        var sxx = 0f; var sxy = 0f; var sxz = 0f
        var syy = 0f; var syz = 0f; var szz = 0f
        for (k in 0 until 3) {
            val ax = axes[k * 3]; val ay = axes[k * 3 + 1]; val az = axes[k * 3 + 2]
            val cx0 = view[0] * ax + view[4] * ay + view[8] * az
            val cy0 = view[1] * ax + view[5] * ay + view[9] * az
            val cz0 = -(view[2] * ax + view[6] * ay + view[10] * az)
            sxx += cx0 * cx0; sxy += cx0 * cy0; sxz += cx0 * cz0
            syy += cy0 * cy0; syz += cy0 * cz0; szz += cz0 * cz0
        }
        val invZ = 1f / tz
        val invZ2 = invZ * invZ
        val f = frame.fx
        val j00 = f * invZ
        val j02 = -f * camX * invZ2
        val j11 = frame.fy * invZ
        val j12 = -frame.fy * camY * invZ2

        val s00 = sxx * j00 + sxz * j02
        val s01 = sxy * j00 + syz * j02
        val s02 = sxz * j00 + szz * j02
        val a = j00 * s00 + j02 * s02 + 0.3f

        val t00 = sxy * j11 + sxz * j12
        val t01 = syy * j11 + syz * j12
        val t02 = syz * j11 + szz * j12
        val b = j00 * t00 + j02 * t02
        val c = j11 * t01 + j12 * t02 + 0.3f

        val det = a * c - b * b
        if (det <= 0f) return false

        val u = frame.cx + camX * f * invZ
        // Image rows run downward while camera y runs up.
        val v = frame.cy - camY * frame.fy * invZ
        val mid = 0.5f * (a + c)
        val rad = sqrt(maxOf(mid * mid - det, 0f))
        val major = maxOf(mid + rad, 0.01f)
        val radius = minOf(3f * sqrt(major), 96f)
        if (u + radius < 0 || v + radius < 0 || u - radius > frame.width || v - radius > frame.height) {
            return false
        }
        out[0] = u
        out[1] = v
        out[2] = radius
        out[3] = c / det
        out[4] = -b / det
        out[5] = a / det
        return true
    }

    private fun adamStep(
        cloud: GaussianCloud,
        opacityLogit: FloatArray,
        gradColor: FloatArray,
        gradOpacity: FloatArray,
        mColor: FloatArray,
        vColor: FloatArray,
        mOpacity: FloatArray,
        vOpacity: FloatArray,
        step: Int
    ) {
        val lrColor = 0.05f
        val lrOpacity = 0.08f
        val b1 = 0.9f
        val b2 = 0.999f
        val eps = 1e-8f
        val bc1 = 1f - Math.pow(b1.toDouble(), step.toDouble()).toFloat()
        val bc2 = 1f - Math.pow(b2.toDouble(), step.toDouble()).toFloat()

        var i = 0
        while (i < cloud.count) {
            for (c in 0 until 3) {
                val at = i * 3 + c
                val g = gradColor[at]
                mColor[at] = b1 * mColor[at] + (1f - b1) * g
                vColor[at] = b2 * vColor[at] + (1f - b2) * g * g
                val mh = mColor[at] / bc1
                val vh = vColor[at] / bc2
                val next = cloud.color[at] - lrColor * mh / (sqrt(vh) + eps)
                cloud.color[at] = next.coerceIn(0f, 1f)
            }
            val g = gradOpacity[i]
            mOpacity[i] = b1 * mOpacity[i] + (1f - b1) * g
            vOpacity[i] = b2 * vOpacity[i] + (1f - b2) * g * g
            val mh = mOpacity[i] / bc1
            val vh = vOpacity[i] / bc2
            opacityLogit[i] -= lrOpacity * mh / (sqrt(vh) + eps)
            if (opacityLogit[i] > 6f) opacityLogit[i] = 6f
            if (opacityLogit[i] < -6f) opacityLogit[i] = -6f
            cloud.opacity[i] = 1f / (1f + exp(-opacityLogit[i]))
            i++
        }
    }

    /** Adam on the log of a per splat size multiplier, then rebuild the scales. */
    private fun scaleStep(
        cloud: GaussianCloud,
        baseScale: FloatArray,
        scaleLog: FloatArray,
        scaleMul: FloatArray,
        gradScale: FloatArray,
        m: FloatArray,
        v: FloatArray,
        step: Int
    ) {
        val lr = 0.05f
        val b1 = 0.9f
        val b2 = 0.999f
        val eps = 1e-8f
        val bc1 = 1f - Math.pow(b1.toDouble(), step.toDouble()).toFloat()
        val bc2 = 1f - Math.pow(b2.toDouble(), step.toDouble()).toFloat()
        var i = 0
        while (i < cloud.count) {
            // Chain through s = exp(logS): dL/d(logS) = dL/ds * s.
            val g = gradScale[i] * scaleMul[i]
            m[i] = b1 * m[i] + (1f - b1) * g
            v[i] = b2 * v[i] + (1f - b2) * g * g
            val mh = m[i] / bc1
            val vh = v[i] / bc2
            var next = scaleLog[i] - lr * mh / (sqrt(vh) + eps)
            // Keep splats within a quarter to twice their fitted size: beyond that the
            // fit is being overruled by a handful of low resolution photos.
            if (next > 0.7f) next = 0.7f
            if (next < -1.4f) next = -1.4f
            scaleLog[i] = next
            val mul = exp(next)
            scaleMul[i] = mul
            cloud.scale[i * 3] = baseScale[i * 3] * mul
            cloud.scale[i * 3 + 1] = baseScale[i * 3 + 1] * mul
            cloud.scale[i * 3 + 2] = baseScale[i * 3 + 2] * mul
            i++
        }
    }

    private fun logit(p: Float): Float {
        val c = p.coerceIn(0.001f, 0.999f)
        return ln(c / (1f - c))
    }

    /** Renders a view with the current parameters. Used for tests and previews. */
    fun render(cloud: GaussianCloud, frame: KeyframeImage): FloatArray {
        val pixels = frame.width * frame.height
        val r = FloatArray(pixels)
        val g = FloatArray(pixels)
        val b = FloatArray(pixels)
        val t = FloatArray(pixels) { 1f }
        forward(cloud, frame, depthOrder(cloud, frame), r, g, b, t)
        val out = FloatArray(pixels * 3)
        for (i in 0 until pixels) {
            out[i * 3] = r[i]; out[i * 3 + 1] = g[i]; out[i * 3 + 2] = b[i]
        }
        return out
    }
}
