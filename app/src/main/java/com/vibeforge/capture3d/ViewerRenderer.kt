package com.vibeforge.capture3d

import android.graphics.Bitmap
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Draws the saved reconstruction for free exploration. Two vertex buffers are
 * kept: the full cloud, and a decimated one used while the user is dragging,
 * so interaction stays smooth on large captures.
 */
class ViewerRenderer(
    private var points: PointData,
    private val trajectory: List<TrajectorySample>,
    private val camera: ViewerCamera,
    private val cb: Callbacks
) : GLSurfaceView.Renderer {

    interface Callbacks {
        fun onThumbnail(bitmap: Bitmap?)
        fun onFrameInfo(rendered: Int, outsideCapture: Boolean)
    }

    @Volatile var interacting = false
    /** 0 points, 1 surface, 2 surface and points, 3 splats. */
    @Volatile var displayMode = 0
    @Volatile var showGrid = true
    @Volatile var showTrajectory = true
    @Volatile var pointSizeScale = 1f

    private var pointProgram = 0
    private var lineProgram = 0
    private var meshProgram = 0
    private var splatProgram = 0

    private var splatVbo = 0
    private var splatIbo = 0
    private var splatCount = 0
    private var splatSorted = false
    @Volatile private var pendingSplats: GaussianCloud? = null
    @Volatile private var splatsLoaded = false
    private var sorter: SplatSorter? = null
    private val lastSortView = FloatArray(16)
    private var lastSortMs = 0L

    @Volatile var splatSizeScale = 1f

    fun setSplats(cloud: GaussianCloud?) {
        pendingSplats = cloud
        if (cloud == null) {
            splatsLoaded = false
            sorter?.stop()
            sorter = null
        }
    }

    fun hasSplats(): Boolean = splatsLoaded

    private var meshVbo = 0
    private var meshIbo = 0
    private var meshIndexCount = 0
    private var meshDrawCount = 0
    private var meshIndexed = false
    private var uintIndicesSupported = false
    @Volatile private var pendingMesh: Mesh? = null
    @Volatile private var meshLoaded = false

    /** Hands a new surface to the GL thread; upload happens on the next frame. */
    fun setMesh(mesh: Mesh?) {
        pendingMesh = mesh
        if (mesh == null) meshLoaded = false
    }

    fun hasMesh(): Boolean = meshLoaded

    private var fullVbo = 0
    private var lodVbo = 0
    private var lodCount = 0
    private var gridVbo = 0
    private var gridVertices = 0
    private var trajVbo = 0
    private var trajVertices = 0
    private var poseVbo = 0
    private var poseVertices = 0

    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)

    private var width = 1
    private var height = 1
    private var floorY = 0f
    private var cameraFov = 55f

    @Volatile private var wantThumbnail = false
    private var readBuffer: ByteBuffer? = null

    @Volatile private var poseMarkers: FloatArray? = null
    @Volatile private var poseMarkersDirty = false
    @Volatile private var pendingPoints: PointData? = null

    /** Swaps in a new cloud; the upload happens on the GL thread. */
    fun replacePoints(next: PointData) {
        pendingPoints = next
    }

    private var lastInfoMs = 0L

    fun setPoseMarkers(data: FloatArray) {
        poseMarkers = data
        poseMarkersDirty = true
    }

    fun requestThumbnail() {
        wantThumbnail = true
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        try {
            GLES20.glClearColor(0.043f, 0.055f, 0.075f, 1f)
            GLES20.glEnable(GLES20.GL_DEPTH_TEST)
            pointProgram = GlUtil.program(GlUtil.POINT_VS, GlUtil.POINT_FS)
            lineProgram = GlUtil.program(GlUtil.LINE_VS, GlUtil.LINE_FS)
            meshProgram = GlUtil.program(GlUtil.MESH_VS, GlUtil.MESH_FS)
            splatProgram = GlUtil.program(GlUtil.SPLAT_VS, GlUtil.SPLAT_FS)
            val ext = GLES20.glGetString(GLES20.GL_EXTENSIONS) ?: ""
            uintIndicesSupported = ext.contains("element_index_uint")
            uploadPoints()
            buildGrid()
            buildTrajectory()
        } catch (t: Throwable) {
            Diag.note("Viewer GL setup failed: " + (t.message ?: t.javaClass.simpleName))
        }
    }

    private fun releasePointBuffers() {
        val ids = if (lodVbo != 0 && lodVbo != fullVbo) intArrayOf(fullVbo, lodVbo) else intArrayOf(fullVbo)
        if (fullVbo != 0) GLES20.glDeleteBuffers(ids.size, ids, 0)
        fullVbo = 0
        lodVbo = 0
        lodCount = 0
    }

    private fun uploadPoints() {
        if (points.count == 0) return
        floorY = points.floorY()

        val chunk = 65536
        val staging = GlUtil.directFloatBuffer(chunk * 6)

        fullVbo = GlUtil.createBuffer()
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, fullVbo)
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, points.count * 24, null, GLES20.GL_STATIC_DRAW)
        var i = 0
        while (i < points.count) {
            val n = minOf(chunk, points.count - i)
            staging.clear()
            staging.put(points.data, i * 6, n * 6)
            staging.position(0)
            GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, i * 24, n * 24, staging)
            i += n
        }
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)

        val stride = if (points.count > LOD_TARGET) (points.count + LOD_TARGET - 1) / LOD_TARGET else 1
        lodCount = if (stride <= 1) points.count else (points.count + stride - 1) / stride
        if (stride > 1) {
            lodVbo = GlUtil.createBuffer()
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, lodVbo)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, lodCount * 24, null, GLES20.GL_STATIC_DRAW)
            var src = 0
            var written = 0
            while (src < points.count) {
                staging.clear()
                var n = 0
                while (src < points.count && n < chunk) {
                    val o = src * 6
                    staging.put(points.data, o, 6)
                    n++
                    src += stride
                }
                staging.position(0)
                GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, written * 24, n * 24, staging)
                written += n
            }
            lodCount = written
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        } else {
            lodVbo = fullVbo
        }
    }

    private fun buildGrid() {
        val half = 20
        val step = 0.5f
        val verts = FloatArray((half * 2 + 1) * 4 * 3)
        var o = 0
        val extent = half * step
        for (k in -half..half) {
            val c = k * step
            verts[o++] = -extent; verts[o++] = 0f; verts[o++] = c
            verts[o++] = extent; verts[o++] = 0f; verts[o++] = c
            verts[o++] = c; verts[o++] = 0f; verts[o++] = -extent
            verts[o++] = c; verts[o++] = 0f; verts[o++] = extent
        }
        gridVertices = o / 3
        val fb = GlUtil.bufferOf(verts)
        gridVbo = GlUtil.createBuffer()
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, gridVbo)
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, o * 4, fb, GLES20.GL_STATIC_DRAW)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun buildTrajectory() {
        if (trajectory.isEmpty()) return
        val verts = FloatArray(trajectory.size * 3)
        var o = 0
        for (s in trajectory) {
            verts[o++] = s.x; verts[o++] = s.y; verts[o++] = s.z
        }
        trajVertices = trajectory.size
        val fb = GlUtil.bufferOf(verts)
        trajVbo = GlUtil.createBuffer()
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, trajVbo)
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, verts.size * 4, fb, GLES20.GL_STATIC_DRAW)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun uploadPoseMarkers() {
        val data = poseMarkers ?: return
        poseMarkersDirty = false
        poseVertices = data.size / 3
        if (poseVertices == 0) return
        if (poseVbo == 0) poseVbo = GlUtil.createBuffer()
        val fb = GlUtil.bufferOf(data)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, poseVbo)
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, data.size * 4, fb, GLES20.GL_DYNAMIC_DRAW)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
        width = w
        height = h
        GLES20.glViewport(0, 0, w, h)
    }

    override fun onDrawFrame(gl: GL10?) {
        try {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            val next = pendingPoints
            if (next != null) {
                pendingPoints = null
                points = next
                releasePointBuffers()
                uploadPoints()
            }
            val nextSplats = pendingSplats
            if (nextSplats != null) {
                pendingSplats = null
                uploadSplats(nextSplats)
            }
            val nextMesh = pendingMesh
            if (nextMesh != null) {
                pendingMesh = null
                uploadMesh(nextMesh)
            }
            if (poseMarkersDirty) uploadPoseMarkers()

            val aspect = width.toFloat() / height.toFloat().coerceAtLeast(1f)
            val fov = synchronized(camera) {
                camera.view(view)
                camera.fov
            }
            cameraFov = fov
            Matrix.perspectiveM(proj, 0, fov, aspect, 0.03f, 300f)
            Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

            drawGrid()
            drawTrajectory()
            var drawn = 0
            if (displayMode == 3 && splatsLoaded) {
                drawSplats()
                drawn = splatCount
            } else {
                if (displayMode != 1 || !meshLoaded) drawn = drawPoints()
                if ((displayMode == 1 || displayMode == 2) && meshLoaded) drawMesh()
            }
            drawPoseMarkers()
            reportInfo(drawn)
            grabThumbnail()
        } catch (t: Throwable) {
            Diag.note("Viewer frame error: " + t.javaClass.simpleName + " " + (t.message ?: ""))
        }
    }

    private fun drawPoints(): Int {
        if (points.count == 0) return 0
        val useLod = interacting && lodVbo != fullVbo
        val vbo = if (useLod) lodVbo else fullVbo
        val count = if (useLod) lodCount else points.count
        if (vbo == 0 || count == 0) return 0

        GLES20.glUseProgram(pointProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(pointProgram, "u_MVP"), 1, false, mvp, 0)
        val base = height * 0.010f * pointSizeScale * (if (useLod) 1.6f else 1f)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(pointProgram, "u_PointScale"), base)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(pointProgram, "u_Alpha"), 1f)
        GlUtil.setFog(
            pointProgram, 0.043f, 0.055f, 0.075f,
            points.radius() * 0.9f, points.radius() * 3.2f
        )
        val pos = GLES20.glGetAttribLocation(pointProgram, "a_Position")
        val col = GLES20.glGetAttribLocation(pointProgram, "a_Color")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, vbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 24, 0)
        GLES20.glVertexAttribPointer(col, 3, GLES20.GL_FLOAT, false, 24, 12)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glEnableVertexAttribArray(col)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, count)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisableVertexAttribArray(col)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
        return count
    }

    /**
     * Interleaves the mesh into one buffer. GLES 2.0 only guarantees 16-bit indices,
     * so on a device without the uint index extension the triangles are expanded to a
     * plain vertex list instead of silently drawing garbage.
     */
    private fun uploadMesh(mesh: Mesh) {
        releaseMeshBuffers()
        val useIndices = uintIndicesSupported
        val chunk = 4096

        if (useIndices) {
            meshVbo = GlUtil.createBuffer()
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, meshVbo)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, mesh.vertexCount * 36, null, GLES20.GL_STATIC_DRAW)
            val staging = GlUtil.directFloatBuffer(chunk * 9)
            var i = 0
            while (i < mesh.vertexCount) {
                val n = minOf(chunk, mesh.vertexCount - i)
                staging.clear()
                var j = 0
                while (j < n) {
                    val v = (i + j) * 3
                    staging.put(mesh.positions[v]); staging.put(mesh.positions[v + 1]); staging.put(mesh.positions[v + 2])
                    staging.put(mesh.normals[v]); staging.put(mesh.normals[v + 1]); staging.put(mesh.normals[v + 2])
                    staging.put(mesh.colors[v]); staging.put(mesh.colors[v + 1]); staging.put(mesh.colors[v + 2])
                    j++
                }
                staging.position(0)
                GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, i * 36, n * 36, staging)
                i += n
            }
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)

            meshIbo = GlUtil.createBuffer()
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, meshIbo)
            val idxBytes = mesh.indices.size * 4
            GLES20.glBufferData(GLES20.GL_ELEMENT_ARRAY_BUFFER, idxBytes, null, GLES20.GL_STATIC_DRAW)
            val ib = java.nio.ByteBuffer.allocateDirect(chunk * 4)
                .order(java.nio.ByteOrder.nativeOrder()).asIntBuffer()
            i = 0
            while (i < mesh.indices.size) {
                val n = minOf(chunk, mesh.indices.size - i)
                ib.clear()
                ib.put(mesh.indices, i, n)
                ib.position(0)
                GLES20.glBufferSubData(GLES20.GL_ELEMENT_ARRAY_BUFFER, i * 4, n * 4, ib)
                i += n
            }
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
            meshIndexCount = mesh.indices.size
            meshIndexed = true
        } else {
            val verts = mesh.indices.size
            meshVbo = GlUtil.createBuffer()
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, meshVbo)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, verts * 36, null, GLES20.GL_STATIC_DRAW)
            val staging = GlUtil.directFloatBuffer(chunk * 9)
            var i = 0
            while (i < verts) {
                val n = minOf(chunk, verts - i)
                staging.clear()
                var j = 0
                while (j < n) {
                    val v = mesh.indices[i + j] * 3
                    staging.put(mesh.positions[v]); staging.put(mesh.positions[v + 1]); staging.put(mesh.positions[v + 2])
                    staging.put(mesh.normals[v]); staging.put(mesh.normals[v + 1]); staging.put(mesh.normals[v + 2])
                    staging.put(mesh.colors[v]); staging.put(mesh.colors[v + 1]); staging.put(mesh.colors[v + 2])
                    j++
                }
                staging.position(0)
                GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, i * 36, n * 36, staging)
                i += n
            }
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
            meshDrawCount = verts
            meshIndexed = false
            Diag.note("No uint index support: mesh drawn unindexed")
        }
        meshLoaded = true
    }

    private fun releaseMeshBuffers() {
        if (meshVbo != 0) GLES20.glDeleteBuffers(1, intArrayOf(meshVbo), 0)
        if (meshIbo != 0) GLES20.glDeleteBuffers(1, intArrayOf(meshIbo), 0)
        meshVbo = 0
        meshIbo = 0
        meshIndexCount = 0
        meshDrawCount = 0
        meshLoaded = false
    }

    private fun drawMesh() {
        if (meshVbo == 0) return
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glUseProgram(meshProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(meshProgram, "u_MVP"), 1, false, mvp, 0)
        GLES20.glUniform3f(GLES20.glGetUniformLocation(meshProgram, "u_Light"), 0.4f, 0.85f, 0.35f)
        GlUtil.setFog(
            meshProgram, 0.043f, 0.055f, 0.075f,
            points.radius() * 0.9f, points.radius() * 3.2f
        )
        val pos = GLES20.glGetAttribLocation(meshProgram, "a_Position")
        val nrm = GLES20.glGetAttribLocation(meshProgram, "a_Normal")
        val col = GLES20.glGetAttribLocation(meshProgram, "a_Color")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, meshVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 36, 0)
        GLES20.glVertexAttribPointer(nrm, 3, GLES20.GL_FLOAT, false, 36, 12)
        GLES20.glVertexAttribPointer(col, 3, GLES20.GL_FLOAT, false, 36, 24)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glEnableVertexAttribArray(nrm)
        GLES20.glEnableVertexAttribArray(col)
        if (meshIndexed) {
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, meshIbo)
            GLES20.glDrawElements(GLES20.GL_TRIANGLES, meshIndexCount, GLES20.GL_UNSIGNED_INT, 0)
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
        } else {
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, meshDrawCount)
        }
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisableVertexAttribArray(nrm)
        GLES20.glDisableVertexAttribArray(col)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun uploadSplats(cloud: GaussianCloud) {
        releaseSplatBuffers()
        val chunk = 4096
        splatVbo = GlUtil.createBuffer()
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, splatVbo)
        GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, cloud.count * SPLAT_STRIDE, null, GLES20.GL_STATIC_DRAW)
        val staging = GlUtil.directFloatBuffer(chunk * 16)
        val axes = FloatArray(9)
        var i = 0
        while (i < cloud.count) {
            val n = minOf(chunk, cloud.count - i)
            staging.clear()
            var j = 0
            while (j < n) {
                val g = i + j
                staging.put(cloud.pos[g * 3]); staging.put(cloud.pos[g * 3 + 1]); staging.put(cloud.pos[g * 3 + 2])
                cloud.axes(g, axes)
                staging.put(axes, 0, 9)
                staging.put(cloud.color[g * 3]); staging.put(cloud.color[g * 3 + 1]); staging.put(cloud.color[g * 3 + 2])
                staging.put(cloud.opacity[g])
                j++
            }
            staging.position(0)
            GLES20.glBufferSubData(GLES20.GL_ARRAY_BUFFER, i * SPLAT_STRIDE, n * SPLAT_STRIDE, staging)
            i += n
        }
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)

        splatCount = cloud.count
        // Correct blending needs sorted draw order, which needs 32 bit indices.
        splatSorted = uintIndicesSupported && cloud.count > 0
        if (splatSorted) {
            splatIbo = GlUtil.createBuffer()
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, splatIbo)
            GLES20.glBufferData(GLES20.GL_ELEMENT_ARRAY_BUFFER, cloud.count * 4, null, GLES20.GL_DYNAMIC_DRAW)
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
            val s = SplatSorter(cloud)
            s.start()
            sorter = s
            lastSortMs = 0
        } else {
            Diag.note("No uint index support: splats drawn unsorted")
        }
        splatsLoaded = true
    }

    private fun releaseSplatBuffers() {
        if (splatVbo != 0) GLES20.glDeleteBuffers(1, intArrayOf(splatVbo), 0)
        if (splatIbo != 0) GLES20.glDeleteBuffers(1, intArrayOf(splatIbo), 0)
        splatVbo = 0
        splatIbo = 0
        splatCount = 0
        sorter?.stop()
        sorter = null
        splatsLoaded = false
    }

    private val indexStaging = java.nio.ByteBuffer.allocateDirect(4096 * 4)
        .order(java.nio.ByteOrder.nativeOrder()).asIntBuffer()

    private fun updateSplatOrder() {
        val s = sorter ?: return
        val fresh = s.take()
        if (fresh != null) {
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, splatIbo)
            var i = 0
            while (i < fresh.size) {
                val n = minOf(4096, fresh.size - i)
                indexStaging.clear()
                indexStaging.put(fresh, i, n)
                indexStaging.position(0)
                GLES20.glBufferSubData(GLES20.GL_ELEMENT_ARRAY_BUFFER, i * 4, n * 4, indexStaging)
                i += n
            }
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
        }
        // Re-sorting only matters once the viewpoint has actually moved.
        val now = System.currentTimeMillis()
        if (now - lastSortMs < 120) return
        var delta = 0f
        for (k in 0 until 16) delta += Math.abs(view[k] - lastSortView[k])
        if (delta < 0.008f && lastSortMs != 0L) return
        System.arraycopy(view, 0, lastSortView, 0, 16)
        lastSortMs = now
        s.request(view)
    }

    private fun drawSplats() {
        if (splatVbo == 0 || splatCount == 0) return
        if (splatSorted) updateSplatOrder()

        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glDepthMask(false)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)

        GLES20.glUseProgram(splatProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(splatProgram, "u_View"), 1, false, view, 0)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(splatProgram, "u_Proj"), 1, false, proj, 0)
        GLES20.glUniform2f(GLES20.glGetUniformLocation(splatProgram, "u_Viewport"), width.toFloat(), height.toFloat())
        // Focal length in pixels, from the vertical field of view.
        val fovRad = Math.toRadians((cameraFov / 2f).toDouble())
        val focal = (height / 2f) / Math.tan(fovRad).toFloat()
        GLES20.glUniform1f(GLES20.glGetUniformLocation(splatProgram, "u_Focal"), focal)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(splatProgram, "u_SizeScale"), splatSizeScale)

        val center = GLES20.glGetAttribLocation(splatProgram, "a_Center")
        val axis0 = GLES20.glGetAttribLocation(splatProgram, "a_Axis0")
        val axis1 = GLES20.glGetAttribLocation(splatProgram, "a_Axis1")
        val axis2 = GLES20.glGetAttribLocation(splatProgram, "a_Axis2")
        val col = GLES20.glGetAttribLocation(splatProgram, "a_Color")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, splatVbo)
        GLES20.glVertexAttribPointer(center, 3, GLES20.GL_FLOAT, false, SPLAT_STRIDE, 0)
        GLES20.glVertexAttribPointer(axis0, 3, GLES20.GL_FLOAT, false, SPLAT_STRIDE, 12)
        GLES20.glVertexAttribPointer(axis1, 3, GLES20.GL_FLOAT, false, SPLAT_STRIDE, 24)
        GLES20.glVertexAttribPointer(axis2, 3, GLES20.GL_FLOAT, false, SPLAT_STRIDE, 36)
        GLES20.glVertexAttribPointer(col, 4, GLES20.GL_FLOAT, false, SPLAT_STRIDE, 48)
        GLES20.glEnableVertexAttribArray(center)
        GLES20.glEnableVertexAttribArray(axis0)
        GLES20.glEnableVertexAttribArray(axis1)
        GLES20.glEnableVertexAttribArray(axis2)
        GLES20.glEnableVertexAttribArray(col)

        if (splatSorted) {
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, splatIbo)
            GLES20.glDrawElements(GLES20.GL_POINTS, splatCount, GLES20.GL_UNSIGNED_INT, 0)
            GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, 0)
        } else {
            GLES20.glDrawArrays(GLES20.GL_POINTS, 0, splatCount)
        }

        GLES20.glDisableVertexAttribArray(center)
        GLES20.glDisableVertexAttribArray(axis0)
        GLES20.glDisableVertexAttribArray(axis1)
        GLES20.glDisableVertexAttribArray(axis2)
        GLES20.glDisableVertexAttribArray(col)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)

        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glDepthMask(true)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
    }

    private fun drawGrid() {
        if (!showGrid || gridVbo == 0) return
        val m = FloatArray(16)
        Matrix.setIdentityM(m, 0)
        Matrix.translateM(m, 0, 0f, floorY, 0f)
        val out = FloatArray(16)
        Matrix.multiplyMM(out, 0, mvp, 0, m, 0)
        GLES20.glUseProgram(lineProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(lineProgram, "u_MVP"), 1, false, out, 0)
        GLES20.glUniform4f(GLES20.glGetUniformLocation(lineProgram, "u_Color"), 0.16f, 0.20f, 0.26f, 1f)
        val pos = GLES20.glGetAttribLocation(lineProgram, "a_Position")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, gridVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 12, 0)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glLineWidth(1f)
        GLES20.glDrawArrays(GLES20.GL_LINES, 0, gridVertices)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun drawTrajectory() {
        if (!showTrajectory || trajVbo == 0 || trajVertices < 2) return
        GLES20.glUseProgram(lineProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(lineProgram, "u_MVP"), 1, false, mvp, 0)
        GLES20.glUniform4f(GLES20.glGetUniformLocation(lineProgram, "u_Color"), 0.30f, 0.64f, 1f, 1f)
        val pos = GLES20.glGetAttribLocation(lineProgram, "a_Position")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, trajVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 12, 0)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glLineWidth(3f)
        GLES20.glDrawArrays(GLES20.GL_LINE_STRIP, 0, trajVertices)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun drawPoseMarkers() {
        if (poseVbo == 0 || poseVertices == 0) return
        GLES20.glUseProgram(lineProgram)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(lineProgram, "u_MVP"), 1, false, mvp, 0)
        GLES20.glUniform4f(GLES20.glGetUniformLocation(lineProgram, "u_Color"), 1f, 0.72f, 0.33f, 1f)
        val pos = GLES20.glGetAttribLocation(lineProgram, "a_Position")
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, poseVbo)
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 12, 0)
        GLES20.glEnableVertexAttribArray(pos)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, poseVertices)
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun reportInfo(drawn: Int) {
        val now = System.currentTimeMillis()
        if (now - lastInfoMs < 400) return
        lastInfoMs = now
        var outside = false
        if (points.count > 0) {
            val eye = FloatArray(3)
            synchronized(camera) {
                eye[0] = camera.eyeX(); eye[1] = camera.eyeY(); eye[2] = camera.eyeZ()
            }
            val d = M.dist(eye[0], eye[1], eye[2], points.centerX(), points.centerY(), points.centerZ())
            outside = d > points.radius() * 2.6f
        }
        cb.onFrameInfo(drawn, outside)
    }

    private fun grabThumbnail() {
        if (!wantThumbnail) return
        wantThumbnail = false
        try {
            val w = width
            val h = height
            if (w <= 0 || h <= 0) {
                cb.onThumbnail(null)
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
            val targetW = 320
            val targetH = (h.toFloat() / w.toFloat() * targetW).toInt().coerceAtLeast(1)
            val small = Bitmap.createScaledBitmap(flipped, targetW, targetH, true)
            if (small !== flipped) flipped.recycle()
            cb.onThumbnail(small)
        } catch (t: Throwable) {
            Diag.note("Thumbnail failed: " + (t.message ?: ""))
            cb.onThumbnail(null)
        }
    }

    companion object {
        const val LOD_TARGET = 250_000
        /** center 3 + three axes 9 + colour and opacity 4, as floats. */
        const val SPLAT_STRIDE = 16 * 4
    }
}
