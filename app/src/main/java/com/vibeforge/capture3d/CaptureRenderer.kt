package com.vibeforge.capture3d

import android.graphics.Bitmap
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import com.google.ar.core.Camera
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs

enum class DepthKind { RAW, SMOOTH, NONE }

/**
 * Runs on the GL thread. Pulls ARCore frames, draws the camera image and the
 * reconstruction so far, and hands selected keyframes to the Reconstructor.
 * No fusion work happens here.
 */
class CaptureRenderer(
    private val rec: Reconstructor,
    private val quality: Quality,
    private val batterySaver: Boolean,
    private val cb: Callbacks
) : GLSurfaceView.Renderer {

    interface Callbacks {
        fun onStats(stats: CaptureStats)
        fun onPreviewReady(bitmap: Bitmap?)
    }

    @Volatile var session: Session? = null
    @Volatile var depthKind: DepthKind = DepthKind.NONE
    @Volatile var integrating = true
    @Volatile var finished = false

    private var cameraTexId = 0
    private var bgProgram = 0
    private var pointProgram = 0
    private var lineProgram = 0

    private var pointVbo = 0
    private var pointCount = 0
    private var lineVbo = 0

    private val quadCoords: FloatBuffer = GlUtil.bufferOf(
        floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    )
    private val quadTex: FloatBuffer = GlUtil.directFloatBuffer(8)
    private var texCoordsValid = false

    // Corners of the camera texture, used to find which rows of the CPU image the
    // depth image actually covers.
    private val texCorners: FloatBuffer = GlUtil.bufferOf(
        floatArrayOf(0f, 0f, 0f, 1f, 1f, 0f, 1f, 1f)
    )
    private val imageCorners: FloatBuffer = GlUtil.directFloatBuffer(8)

    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val orthoMatrix = FloatArray(16)
    private val miniView = FloatArray(16)

    private var displayRotation = 0
    private var surfaceW = 1
    private var surfaceH = 1
    @Volatile private var geometryDirty = true

    // keyframe gating
    private val lastPos = FloatArray(3)
    private val lastQuat = FloatArray(4)
    private val curQuat = FloatArray(4)
    private var haveLast = false
    private val framePos = FloatArray(3)
    private var haveFramePos = false
    private var lastKeyframeMs = 0L
    private var lastFrameMs = 0L
    private var keyframes = 0

    // trajectory
    private val trajectory = ArrayList<TrajectorySample>()
    private val trajectoryFloats = FloatArray(MAX_TRAJECTORY * 3)
    private var trajectoryFloatCount = 0
    private var lastTrajPos = FloatArray(3)
    private var haveTrajPos = false
    private val trajBuffer: FloatBuffer = GlUtil.directFloatBuffer(MAX_TRAJECTORY * 3)

    private val stats = CaptureStats()
    private var lastStatsMs = 0L
    private var startedMs = System.currentTimeMillis()
    private var lastGuidanceChange = 0L
    private var lowNewSince = 0L

    @Volatile private var wantPreview = false
    private var readBuffer: ByteBuffer? = null

    private val minIntervalMs = if (batterySaver) quality.minIntervalMs * 2 else quality.minIntervalMs

    fun trajectorySnapshot(): List<TrajectorySample> = synchronized(trajectory) { ArrayList(trajectory) }

    fun keyframeCount(): Int = keyframes

    fun requestPreview() {
        wantPreview = true
    }

    fun onDisplayChanged(rotation: Int, width: Int, height: Int) {
        displayRotation = rotation
        surfaceW = width
        surfaceH = height
        geometryDirty = true
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        try {
            GLES20.glClearColor(0.04f, 0.05f, 0.07f, 1f)
            cameraTexId = GlUtil.createExternalTexture()
            bgProgram = GlUtil.program(GlUtil.BACKGROUND_VS, GlUtil.BACKGROUND_FS)
            pointProgram = GlUtil.program(GlUtil.POINT_VS, GlUtil.POINT_FS)
            lineProgram = GlUtil.program(GlUtil.LINE_VS, GlUtil.LINE_FS)
            pointVbo = GlUtil.createBuffer()
            lineVbo = GlUtil.createBuffer()
            texCoordsValid = false
            startedMs = System.currentTimeMillis()
        } catch (t: Throwable) {
            Diag.note("GL setup failed: " + (t.message ?: t.javaClass.simpleName))
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceW = width
        surfaceH = height
        geometryDirty = true
        GLES20.glViewport(0, 0, width, height)
    }

    fun cameraTextureId(): Int = cameraTexId

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        if (cameraTexId == 0) return
        try {
            if (geometryDirty) {
                s.setDisplayGeometry(displayRotation, surfaceW, surfaceH)
                geometryDirty = false
                texCoordsValid = false
            }
            s.setCameraTextureName(cameraTexId)
            val frame = s.update()
            drawBackground(frame)

            val camera = frame.camera
            camera.getProjectionMatrix(projMatrix, 0, 0.05f, 100f)
            camera.getViewMatrix(viewMatrix, 0)

            handleTracking(frame, camera)
            uploadPreviewIfNeeded()
            drawScene()
            drawMinimap()
            publishStats(camera)
            grabPreviewIfRequested()
        } catch (t: Throwable) {
            Diag.note("Frame error: " + t.javaClass.simpleName + " " + (t.message ?: ""))
        }
    }

    // --- camera image ------------------------------------------------------

    private fun drawBackground(frame: Frame) {
        if (frame.hasDisplayGeometryChanged() || !texCoordsValid) {
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, quadCoords,
                Coordinates2d.TEXTURE_NORMALIZED, quadTex
            )
            quadCoords.position(0)
            quadTex.position(0)
            texCoordsValid = true
        }
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glUseProgram(bgProgram)
        val pos = GLES20.glGetAttribLocation(bgProgram, "a_Position")
        val tex = GLES20.glGetAttribLocation(bgProgram, "a_TexCoord")
        val sampler = GLES20.glGetUniformLocation(bgProgram, "u_Texture")
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTexId)
        GLES20.glUniform1i(sampler, 0)
        quadCoords.position(0)
        quadTex.position(0)
        GLES20.glVertexAttribPointer(pos, 2, GLES20.GL_FLOAT, false, 0, quadCoords)
        GLES20.glVertexAttribPointer(tex, 2, GLES20.GL_FLOAT, false, 0, quadTex)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glEnableVertexAttribArray(tex)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisableVertexAttribArray(tex)
        GLES20.glDepthMask(true)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
    }

    // --- tracking and keyframes -------------------------------------------

    private fun handleTracking(frame: Frame, camera: Camera) {
        val now = System.currentTimeMillis()
        val dt = if (lastFrameMs == 0L) 0.033f else (now - lastFrameMs) / 1000f
        lastFrameMs = now

        if (camera.trackingState != TrackingState.TRACKING) {
            stats.tracking = "Tracking lost"
            stats.trackingGood = false
            stats.guidance = "Move slowly and point at a textured surface"
            haveLast = false
            haveFramePos = false
            return
        }
        stats.tracking = "Good"
        stats.trackingGood = true

        val pose = camera.pose
        val px = pose.tx(); val py = pose.ty(); val pz = pose.tz()
        curQuat[0] = pose.qx(); curQuat[1] = pose.qy(); curQuat[2] = pose.qz(); curQuat[3] = pose.qw()

        if (!rec.originSet) rec.setOrigin(px, py, pz)

        recordTrajectory(px, py, pz)

        if (!integrating || finished) return

        // Speed is the displacement since the PREVIOUS FRAME over that frame's interval.
        // Measuring it against the last keyframe instead latches the gate shut: the
        // distance keeps growing while the frame interval stays tiny.
        val speed = if (dt > 0.001f && haveFramePos) {
            M.dist(px, py, pz, framePos[0], framePos[1], framePos[2]) / dt
        } else {
            0f
        }
        framePos[0] = px; framePos[1] = py; framePos[2] = pz
        haveFramePos = true

        var moved = 0f
        var rotated = 0f
        if (haveLast) {
            moved = M.dist(px, py, pz, lastPos[0], lastPos[1], lastPos[2])
            rotated = M.quatAngle(curQuat, lastQuat)
        }
        val sinceKeyframe = now - lastKeyframeMs

        if (speed > 2.0f) {
            stats.guidance = "Moving too fast — slow down"
            return
        }

        val due = !haveLast ||
            moved > quality.keyframeDist ||
            rotated > quality.keyframeAngle ||
            sinceKeyframe > 1000
        if (!due || sinceKeyframe < minIntervalMs) return

        if (captureKeyframe(frame, camera)) {
            lastPos[0] = px; lastPos[1] = py; lastPos[2] = pz
            System.arraycopy(curQuat, 0, lastQuat, 0, 4)
            haveLast = true
            lastKeyframeMs = now
            keyframes++
        }
    }

    private fun recordTrajectory(px: Float, py: Float, pz: Float) {
        val lx = px - rec.originX
        val ly = py - rec.originY
        val lz = pz - rec.originZ
        if (haveTrajPos && M.dist(lx, ly, lz, lastTrajPos[0], lastTrajPos[1], lastTrajPos[2]) < 0.08f) return
        lastTrajPos[0] = lx; lastTrajPos[1] = ly; lastTrajPos[2] = lz
        haveTrajPos = true
        synchronized(trajectory) {
            if (trajectory.size < MAX_TRAJECTORY) {
                trajectory.add(
                    TrajectorySample(
                        lx, ly, lz,
                        curQuat[0], curQuat[1], curQuat[2], curQuat[3],
                        (System.currentTimeMillis() - startedMs) / 1000f
                    )
                )
                if (trajectoryFloatCount + 3 <= trajectoryFloats.size) {
                    trajectoryFloats[trajectoryFloatCount] = lx
                    trajectoryFloats[trajectoryFloatCount + 1] = ly
                    trajectoryFloats[trajectoryFloatCount + 2] = lz
                    trajectoryFloatCount += 3
                }
            }
        }
    }

    /** Copies one frame's depth, confidence and colour out of ARCore and queues it. */
    private fun captureKeyframe(frame: Frame, camera: Camera): Boolean {
        if (depthKind == DepthKind.NONE) return false
        var depthImage: Image? = null
        var confImage: Image? = null
        var colorImage: Image? = null
        try {
            val di: Image = if (depthKind == DepthKind.RAW) frame.acquireRawDepthImage16Bits()
            else frame.acquireDepthImage16Bits()
            depthImage = di
            if (depthKind == DepthKind.RAW) {
                confImage = try {
                    frame.acquireRawDepthConfidenceImage()
                } catch (e: Exception) {
                    null
                }
            }
            colorImage = try {
                frame.acquireCameraImage()
            } catch (e: Exception) {
                null
            }

            val dw = di.width
            val dh = di.height
            stats.depthW = dw
            stats.depthH = dh
            if (dw <= 0 || dh <= 0) return false

            val job = rec.obtain()
            job.ensureDepth(dw * dh)
            job.dw = dw
            job.dh = dh

            val dPlane = di.planes[0]
            val dBuf: ShortBuffer = dPlane.buffer.duplicate()
                .order(ByteOrder.nativeOrder()).asShortBuffer()
            val rowShorts = if (dPlane.rowStride >= 2) dPlane.rowStride / 2 else dw
            val dLimit = dBuf.limit()
            var row = 0
            while (row < dh) {
                val src = row * rowShorts
                val dst = row * dw
                var col = 0
                while (col < dw) {
                    val at = src + col
                    job.depth[dst + col] = if (at < dLimit) dBuf.get(at) else 0
                    col++
                }
                row++
            }

            job.hasConf = false
            val ci = confImage
            if (ci != null && ci.width == dw && ci.height == dh) {
                val cPlane = ci.planes[0]
                val cBuf = cPlane.buffer.duplicate()
                val cRow = cPlane.rowStride
                val cPix = if (cPlane.pixelStride > 0) cPlane.pixelStride else 1
                val cLimit = cBuf.limit()
                var r2 = 0
                while (r2 < dh) {
                    val dst = r2 * dw
                    var col = 0
                    while (col < dw) {
                        val at = r2 * cRow + col * cPix
                        job.conf[dst + col] = if (at < cLimit) cBuf.get(at) else 0
                        col++
                    }
                    r2++
                }
                job.hasConf = true
            }

            job.hasColor = false
            val colorImg = colorImage
            if (colorImg != null) {
                val cw = colorImg.width
                val ch = colorImg.height
                val yP = colorImg.planes[0]
                val uP = colorImg.planes[1]
                val vP = colorImg.planes[2]
                val yBuf = yP.buffer.duplicate()
                val uBuf = uP.buffer.duplicate()
                val vBuf = vP.buffer.duplicate()
                yBuf.rewind(); uBuf.rewind(); vBuf.rewind()
                val ySize = yBuf.remaining()
                val uSize = uBuf.remaining()
                val vSize = vBuf.remaining()
                job.ensureColor(ySize, uSize, vSize)
                yBuf.get(job.y, 0, ySize)
                uBuf.get(job.u, 0, uSize)
                vBuf.get(job.v, 0, vSize)
                job.yRow = yP.rowStride
                job.uRow = uP.rowStride
                job.vRow = vP.rowStride
                job.uPix = uP.pixelStride
                job.vPix = vP.pixelStride
                job.cw = cw
                job.ch = ch
                job.hasColor = true

                texCorners.position(0)
                imageCorners.position(0)
                frame.transformCoordinates2d(
                    Coordinates2d.TEXTURE_NORMALIZED, texCorners,
                    Coordinates2d.IMAGE_PIXELS, imageCorners
                )
                texCorners.position(0)
                imageCorners.position(0)
                val minY = Math.round(imageCorners.get(1))
                val maxY = Math.round(imageCorners.get(3))
                job.colorMinY = minY.coerceIn(0, ch - 1)
                job.colorRegionHeight = (maxY - minY).coerceIn(1, ch - job.colorMinY)
            }

            // The depth image is aligned with the camera texture, not the CPU image,
            // so the texture intrinsics are the ones to scale down to depth resolution.
            val intr = camera.textureIntrinsics
            val focal = intr.focalLength
            val principal = intr.principalPoint
            val dims = intr.imageDimensions
            val sxScale = dw.toFloat() / dims[0].toFloat()
            val syScale = dh.toFloat() / dims[1].toFloat()
            job.fx = focal[0] * sxScale
            job.fy = focal[1] * syScale
            job.cx = principal[0] * sxScale
            job.cy = principal[1] * syScale

            camera.pose.toMatrix(job.cam, 0)
            rec.submit(job)
            return true
        } catch (e: Exception) {
            val problem = e.javaClass.simpleName + " " + (e.message ?: "")
            stats.lastProblem = problem
            Diag.note("Keyframe skipped: " + problem)
            return false
        } finally {
            depthImage?.close()
            confImage?.close()
            colorImage?.close()
        }
    }

    // --- drawing the reconstruction ---------------------------------------

    private fun uploadPreviewIfNeeded() {
        synchronized(rec.previewLock) {
            if (!rec.previewDirty) return
            val n = rec.previewCount
            rec.previewBuffer.position(0)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, pointVbo)
            GLES20.glBufferData(
                GLES20.GL_ARRAY_BUFFER, n * 6 * 4, rec.previewBuffer, GLES20.GL_DYNAMIC_DRAW
            )
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
            pointCount = n
            rec.previewDirty = false
        }
    }

    private fun buildMvp() {
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.translateM(modelMatrix, 0, rec.originX, rec.originY, rec.originZ)
        Matrix.multiplyMM(vpMatrix, 0, projMatrix, 0, viewMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, vpMatrix, 0, modelMatrix, 0)
    }

    private fun drawScene() {
        if (pointCount == 0) return
        buildMvp()
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glUseProgram(pointProgram)
        val mvp = GLES20.glGetUniformLocation(pointProgram, "u_MVP")
        val scale = GLES20.glGetUniformLocation(pointProgram, "u_PointScale")
        val alpha = GLES20.glGetUniformLocation(pointProgram, "u_Alpha")
        val pos = GLES20.glGetAttribLocation(pointProgram, "a_Position")
        val col = GLES20.glGetAttribLocation(pointProgram, "a_Color")
        GLES20.glUniformMatrix4fv(mvp, 1, false, mvpMatrix, 0)
        GLES20.glUniform1f(scale, surfaceH * 0.006f)
        GLES20.glUniform1f(alpha, 0.95f)
        GlUtil.setFog(pointProgram, 0.04f, 0.05f, 0.07f, 3f, 14f)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, pointVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 24, 0)
        GLES20.glVertexAttribPointer(col, 3, GLES20.GL_FLOAT, false, 24, 12)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glEnableVertexAttribArray(col)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, pointCount)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisableVertexAttribArray(col)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    /** Top-down inset showing where the user has already been. */
    private fun drawMinimap() {
        if (pointCount == 0) return
        val size = (minOf(surfaceW, surfaceH) * 0.30f).toInt()
        if (size < 40) return
        val margin = (size * 0.12f).toInt()
        val x = surfaceW - size - margin
        val y = margin

        GLES20.glEnable(GLES20.GL_SCISSOR_TEST)
        GLES20.glScissor(x, y, size, size)
        GLES20.glClearColor(0.05f, 0.06f, 0.09f, 1f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        GLES20.glViewport(x, y, size, size)

        val extent = 6f
        Matrix.orthoM(orthoMatrix, 0, -extent, extent, -extent, extent, -50f, 50f)
        Matrix.setLookAtM(miniView, 0, 0f, 20f, 0f, 0f, 0f, 0f, 0f, 0f, -1f)
        Matrix.multiplyMM(vpMatrix, 0, orthoMatrix, 0, miniView, 0)

        GLES20.glUseProgram(pointProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(pointProgram, "u_MVP"), 1, false, vpMatrix, 0)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(pointProgram, "u_PointScale"), 2.5f)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(pointProgram, "u_Alpha"), 1f)
        GlUtil.setFog(pointProgram, 0.05f, 0.06f, 0.09f, 100f, 1f)
        val pos = GLES20.glGetAttribLocation(pointProgram, "a_Position")
        val col = GLES20.glGetAttribLocation(pointProgram, "a_Color")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, pointVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 24, 0)
        GLES20.glVertexAttribPointer(col, 3, GLES20.GL_FLOAT, false, 24, 12)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glEnableVertexAttribArray(col)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, pointCount)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisableVertexAttribArray(col)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)

        drawTrajectory(vpMatrix)

        GLES20.glDisable(GLES20.GL_SCISSOR_TEST)
        GLES20.glViewport(0, 0, surfaceW, surfaceH)
        GLES20.glClearColor(0.04f, 0.05f, 0.07f, 1f)
    }

    private fun drawTrajectory(matrix: FloatArray) {
        val n = trajectoryFloatCount / 3
        if (n < 2) return
        val fb = trajBuffer
        fb.clear()
        fb.put(trajectoryFloats, 0, n * 3)
        fb.position(0)
        GLES20.glUseProgram(lineProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(lineProgram, "u_MVP"), 1, false, matrix, 0)
        GLES20.glUniform4f(GLES20.glGetUniformLocation(lineProgram, "u_Color"), 0.30f, 0.64f, 1f, 1f)
        val pos = GLES20.glGetAttribLocation(lineProgram, "a_Position")
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 0, fb)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glLineWidth(3f)
        GLES20.glDrawArrays(GLES20.GL_LINE_STRIP, 0, n)
        GLES20.glDisableVertexAttribArray(pos)
    }

    // --- stats and guidance -----------------------------------------------

    private fun publishStats(camera: Camera) {
        val now = System.currentTimeMillis()
        if (now - lastStatsMs < 250) return
        lastStatsMs = now
        stats.points = rec.map.size
        stats.areaM2 = rec.map.areaM2()
        stats.validRatio = rec.lastValidRatio
        stats.newRatio = rec.lastNewRatio
        stats.keyframes = keyframes
        stats.dropped = rec.dropped()
        stats.sampled = rec.lastSampled
        stats.valid = rec.lastValid
        stats.rejZero = rec.rejZero
        stats.rejRange = rec.rejRange
        stats.rejConf = rec.rejConf
        stats.rejEdge = rec.rejEdge
        stats.filters = rec.filterSummary()
        stats.elapsedMs = now - startedMs
        stats.mapFull = rec.map.full
        stats.depthMode = when (depthKind) {
            DepthKind.RAW -> "Raw depth"
            DepthKind.SMOOTH -> "Depth"
            DepthKind.NONE -> "No depth"
        }

        if (stats.trackingGood && integrating && !finished) {
            if (rec.map.full) {
                stats.guidance = "Reconstruction budget reached — finish the capture"
            } else if (depthKind == DepthKind.NONE) {
                stats.guidance = "No depth on this device — geometry will be sparse"
            } else if (keyframes < 3) {
                stats.guidance = "Move slowly around the scene"
            } else if (rec.lastValidRatio < 0.15f) {
                stats.guidance = "Too little depth — move closer, avoid glass and blank walls"
            } else if (rec.lastNewRatio < 0.02f) {
                if (lowNewSince == 0L) lowNewSince = now
                if (now - lowNewSince > 3000) stats.guidance = "Good coverage here — move to a new area"
            } else {
                lowNewSince = 0
                stats.guidance = "Capturing — keep the motion smooth"
            }
            if (rec.lastNewRatio >= 0.02f) lowNewSince = 0
        }
        cb.onStats(stats)
    }

    // --- preview grab ------------------------------------------------------

    private fun grabPreviewIfRequested() {
        if (!wantPreview) return
        wantPreview = false
        try {
            val w = surfaceW
            val h = surfaceH
            if (w <= 0 || h <= 0) {
                cb.onPreviewReady(null)
                return
            }
            val needed = w * h * 4
            val pixels: ByteBuffer = readBuffer?.takeIf { it.capacity() >= needed }
                ?: ByteBuffer.allocateDirect(needed).order(ByteOrder.nativeOrder())
                    .also { readBuffer = it }
            pixels.position(0)
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, pixels)
            pixels.position(0)
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(pixels)
            val flip = android.graphics.Matrix()
            flip.postScale(1f, -1f, w / 2f, h / 2f)
            val flipped = Bitmap.createBitmap(bmp, 0, 0, w, h, flip, true)
            bmp.recycle()
            val targetW = 480
            val targetH = (h.toFloat() / w.toFloat() * targetW).toInt().coerceAtLeast(1)
            val small = Bitmap.createScaledBitmap(flipped, targetW, targetH, true)
            if (small !== flipped) flipped.recycle()
            cb.onPreviewReady(small)
        } catch (t: Throwable) {
            Diag.note("Preview grab failed: " + (t.message ?: ""))
            cb.onPreviewReady(null)
        }
    }

    companion object {
        const val MAX_TRAJECTORY = 4000
    }
}
