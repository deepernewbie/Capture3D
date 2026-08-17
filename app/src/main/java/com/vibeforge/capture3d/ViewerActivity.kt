package com.vibeforge.capture3d

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

class ViewerActivity : Activity(), ViewerRenderer.Callbacks {

    private lateinit var projectDir: File
    private var meta: ProjectMeta? = null
    private var points: PointData? = null
    private var trajectory: List<TrajectorySample> = emptyList()
    private val poses = ArrayList<SavedPose>()
    private var mesh: Mesh? = null
    private var splats: GaussianCloud? = null
    private var pendingSave: File? = null

    private val camera = ViewerCamera()
    private val path = CameraPath()
    private var renderer: ViewerRenderer? = null
    private var glView: GLSurfaceView? = null

    private lateinit var root: FrameLayout
    private lateinit var statsText: TextView
    private lateinit var warnText: TextView
    private lateinit var poseStrip: LinearLayout
    private lateinit var controls: LinearLayout
    private var flyPad: View? = null
    private var pendingPose: SavedPose? = null

    private val ui = Handler(Looper.getMainLooper())
    private var interactionStop: Runnable? = null
    private var playbackTicker: Runnable? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Crash.install(this)
        val id = intent.getStringExtra("projectId")
        root = FrameLayout(this)
        root.setBackgroundColor(Ui.BG)
        setContentView(root)

        if (id == null) {
            showFatal("No project was passed to the viewer")
            return
        }
        projectDir = Store.dir(this, id)

        val loading = Ui.body(this, "Loading capture…")
        loading.gravity = Gravity.CENTER
        loading.setPadding(0, Ui.dp(this, 80), 0, 0)
        root.addView(loading)

        Thread({
            val m = Store.loadMeta(projectDir)
            val p = Store.readPoints(projectDir)
            val t = Store.readTrajectory(projectDir)
            val ps = Store.loadPoses(projectDir)
            val savedMesh = Store.readMesh(projectDir)
            val savedSplats = Store.readSplats(projectDir)
            ui.post {
                root.removeView(loading)
                if (m == null || p == null) {
                    showFatal("This project has no readable reconstruction data.")
                    return@post
                }
                meta = m
                points = p
                trajectory = t
                poses.clear()
                poses.addAll(ps)
                mesh = savedMesh
                splats = savedSplats
                buildScene()
            }
        }, "viewer-load").start()
    }

    private fun showFatal(message: String) {
        val t = Ui.body(this, message)
        t.setPadding(Ui.dp(this, 24), Ui.dp(this, 80), Ui.dp(this, 24), 0)
        root.addView(t)
    }

    // --- scene -------------------------------------------------------------

    private fun buildScene() {
        val p = points ?: return
        camera.frame(p.centerX(), p.centerY(), p.centerZ(), p.radius())

        val r = ViewerRenderer(p, trajectory, camera, this)
        renderer = r
        val gl = GLSurfaceView(this)
        gl.setEGLContextClientVersion(2)
        gl.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        gl.setRenderer(r)
        gl.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        gl.preserveEGLContextOnPause = true
        glView = gl
        root.addView(gl, 0)
        attachTouch(gl)
        root.addView(buildOverlay())
        refreshPoseMarkers()
        refreshPoseStrip()
        mesh?.let {
            r.setMesh(it)
            r.displayMode = 1
        }
        splats?.let {
            r.setSplats(it)
            r.displayMode = 3
        }
        updateStats(0)
    }

    private fun buildOverlay(): View {
        val wrap = Ui.column(this)
        wrap.setPadding(Ui.dp(this, 12), Ui.dp(this, 28), Ui.dp(this, 12), Ui.dp(this, 16))

        val top = Ui.card(this)
        top.background = Ui.rounded(Color.argb(180, 10, 13, 18), 12f, this)
        val name = meta?.name ?: "Capture"
        top.addView(Ui.label(this, name.uppercase()))
        statsText = Ui.small(this, "")
        top.addView(statsText)
        warnText = Ui.small(this, "")
        warnText.setTextColor(Ui.WARN)
        top.addView(warnText)
        wrap.addView(top)

        val filler = View(this)
        wrap.addView(filler, LinearLayout.LayoutParams(1, 0, 1f))

        controls = Ui.column(this)

        controls.addView(
            Ui.weightedRow(
                this,
                Ui.button(this, "Fit", false) { fitScene() },
                Ui.button(this, "Top", false) { setView(0f, ViewerCamera.MAX_PITCH) },
                Ui.button(this, "Front", false) { setView(0f, 0.05f) },
                Ui.button(this, "Start", false) { goToCaptureStart() }
            )
        )

        val strip = HorizontalScrollView(this)
        strip.isHorizontalScrollBarEnabled = false
        poseStrip = Ui.row(this)
        strip.addView(poseStrip)
        controls.addView(strip, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, Ui.dp(this, 92)))

        controls.addView(
            Ui.weightedRow(
                this,
                Ui.button(this, "Add pose", true) { addPose() },
                Ui.button(this, "Play path", false) { playPathDialog() },
                Ui.button(this, "Fly", false) { toggleFly() }
            )
        )
        controls.addView(
            Ui.weightedRow(
                this,
                Ui.button(this, "Display", false) { displayDialog() },
                Ui.button(this, "Export", false) { exportDialog() }
            )
        )

        wrap.addView(controls)
        return wrap
    }

    // --- touch -------------------------------------------------------------

    private var lastX = 0f
    private var lastY = 0f
    private var lastSpan = 0f
    private var pointerMode = 0

    private fun attachTouch(gl: GLSurfaceView) {
        gl.setOnTouchListener { _, event ->
            val r = renderer ?: return@setOnTouchListener false
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    pointerMode = 1
                    lastX = event.x
                    lastY = event.y
                    synchronized(camera) { camera.syncOrbitFromPose() }
                    startInteraction(r)
                }
                MotionEvent.ACTION_POINTER_DOWN -> {
                    pointerMode = 2
                    lastSpan = span(event)
                    lastX = centroidX(event)
                    lastY = centroidY(event)
                    synchronized(camera) { camera.syncOrbitFromPose() }
                    startInteraction(r)
                }
                MotionEvent.ACTION_MOVE -> {
                    if (pointerMode == 2 && event.pointerCount >= 2) {
                        val s = span(event)
                        if (lastSpan > 1f && s > 1f) {
                            synchronized(camera) { camera.zoom(s / lastSpan) }
                        }
                        lastSpan = s
                        val cx = centroidX(event)
                        val cy = centroidY(event)
                        val dx = (cx - lastX) / gl.width.coerceAtLeast(1)
                        val dy = (cy - lastY) / gl.height.coerceAtLeast(1)
                        synchronized(camera) { camera.pan(dx, dy) }
                        lastX = cx
                        lastY = cy
                    } else if (pointerMode == 1) {
                        val dx = (event.x - lastX) / gl.width.coerceAtLeast(1)
                        val dy = (event.y - lastY) / gl.height.coerceAtLeast(1)
                        synchronized(camera) { camera.orbit(dx * 3.4f, dy * 3.4f) }
                        lastX = event.x
                        lastY = event.y
                    }
                    stopPlayback()
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    pointerMode = if (event.pointerCount <= 2) 0 else 2
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    pointerMode = 0
                    endInteraction(r)
                }
            }
            true
        }
    }

    private fun span(e: MotionEvent): Float {
        if (e.pointerCount < 2) return 0f
        val dx = e.getX(0) - e.getX(1)
        val dy = e.getY(0) - e.getY(1)
        return sqrt(dx * dx + dy * dy)
    }

    private fun centroidX(e: MotionEvent): Float =
        if (e.pointerCount < 2) e.x else (e.getX(0) + e.getX(1)) * 0.5f

    private fun centroidY(e: MotionEvent): Float =
        if (e.pointerCount < 2) e.y else (e.getY(0) + e.getY(1)) * 0.5f

    private fun startInteraction(r: ViewerRenderer) {
        r.interacting = true
        interactionStop?.let { ui.removeCallbacks(it) }
    }

    private fun endInteraction(r: ViewerRenderer) {
        val stop = Runnable { r.interacting = false }
        interactionStop = stop
        ui.postDelayed(stop, 220)
    }

    // --- view presets ------------------------------------------------------

    private fun fitScene() {
        val p = points ?: return
        stopPlayback()
        synchronized(camera) { camera.frame(p.centerX(), p.centerY(), p.centerZ(), p.radius()) }
    }

    private fun setView(yaw: Float, pitch: Float) {
        stopPlayback()
        synchronized(camera) {
            camera.poseMode = false
            camera.yaw = yaw
            camera.pitch = pitch
            camera.clamp()
        }
    }

    private fun goToCaptureStart() {
        if (trajectory.isEmpty()) {
            Ui.toast(this, "This capture has no recorded camera path")
            return
        }
        stopPlayback()
        val s = trajectory[0]
        synchronized(camera) {
            camera.poseX = s.x; camera.poseY = s.y; camera.poseZ = s.z
            camera.poseQuat[0] = s.qx; camera.poseQuat[1] = s.qy
            camera.poseQuat[2] = s.qz; camera.poseQuat[3] = s.qw
            camera.poseMode = true
        }
    }

    private fun toggleFly() {
        if (flyPad != null) {
            root.removeView(flyPad)
            flyPad = null
            return
        }
        val pad = Ui.column(this)
        pad.setPadding(Ui.dp(this, 12), 0, 0, Ui.dp(this, 190))
        pad.addView(flyButton("↑") { camera.fly(0.25f, 0f, 0f) })
        val mid = Ui.row(this)
        mid.addView(flyButton("←") { camera.fly(0f, -0.25f, 0f) })
        mid.addView(flyButton("→") { camera.fly(0f, 0.25f, 0f) })
        pad.addView(mid)
        pad.addView(flyButton("↓") { camera.fly(-0.25f, 0f, 0f) })
        val vert = Ui.row(this)
        vert.addView(flyButton("+") { camera.fly(0f, 0f, 0.2f) })
        vert.addView(flyButton("−") { camera.fly(0f, 0f, -0.2f) })
        pad.addView(vert)
        val lp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT
        )
        lp.gravity = Gravity.BOTTOM or Gravity.START
        root.addView(pad, lp)
        flyPad = pad
    }

    private fun flyButton(label: String, action: () -> Unit): Button {
        val b = Ui.button(this, label, false) {
            stopPlayback()
            synchronized(camera) { action() }
        }
        b.background = Ui.rounded(Color.argb(190, 31, 38, 48), 10f, this)
        val p = LinearLayout.LayoutParams(Ui.dp(this, 52), Ui.dp(this, 44))
        p.setMargins(Ui.dp(this, 3), Ui.dp(this, 3), Ui.dp(this, 3), Ui.dp(this, 3))
        b.layoutParams = p
        return b
    }

    // --- poses -------------------------------------------------------------

    private fun addPose() {
        val pos = FloatArray(3)
        val quat = FloatArray(4)
        val p = SavedPose()
        synchronized(camera) {
            camera.readPose(pos, quat)
            p.targetX = camera.targetX; p.targetY = camera.targetY; p.targetZ = camera.targetZ
            p.dist = camera.dist; p.yaw = camera.yaw; p.pitch = camera.pitch; p.fov = camera.fov
        }
        p.px = pos[0]; p.py = pos[1]; p.pz = pos[2]
        p.qx = quat[0]; p.qy = quat[1]; p.qz = quat[2]; p.qw = quat[3]
        p.created = System.currentTimeMillis()
        p.name = String.format("Pose %02d", poses.size + 1)
        p.thumb = "pose_" + p.created + ".jpg"
        poses.add(p)
        pendingPose = p
        savePoses()
        refreshPoseStrip()
        refreshPoseMarkers()
        renderer?.requestThumbnail()
    }

    override fun onThumbnail(bitmap: Bitmap?) {
        val p = pendingPose
        pendingPose = null
        if (bitmap == null || p == null) return
        Thread({
            try {
                Store.saveJpeg(File(projectDir, "thumbnails/" + p.thumb), bitmap, 80)
            } catch (e: Exception) {
                Diag.note("Pose thumbnail failed: " + (e.message ?: ""))
            }
            bitmap.recycle()
            ui.post { refreshPoseStrip() }
        }, "pose-thumb").start()
    }

    override fun onFrameInfo(rendered: Int, outsideCapture: Boolean) {
        ui.post {
            updateStats(rendered)
            warnText.text = if (outsideCapture) "Viewpoint outside reliable capture area" else ""
        }
    }

    private fun savePoses() {
        try {
            Store.savePoses(projectDir, poses)
        } catch (e: Exception) {
            Ui.toast(this, "Poses could not be saved: " + (e.message ?: ""))
        }
    }

    private fun refreshPoseMarkers() {
        val data = FloatArray(poses.size * 3)
        for (i in poses.indices) {
            data[i * 3] = poses[i].px
            data[i * 3 + 1] = poses[i].py
            data[i * 3 + 2] = poses[i].pz
        }
        renderer?.setPoseMarkers(data)
    }

    private fun refreshPoseStrip() {
        poseStrip.removeAllViews()
        if (poses.isEmpty()) {
            val hint = Ui.small(this, "No saved poses yet. Frame a view and tap Add pose.")
            hint.setPadding(Ui.dp(this, 8), Ui.dp(this, 26), 0, 0)
            poseStrip.addView(hint)
            return
        }
        for (i in poses.indices) {
            val p = poses[i]
            val chip = Ui.column(this)
            chip.background = Ui.rounded(Color.argb(190, 31, 38, 48), 10f, this)
            chip.setPadding(Ui.dp(this, 6), Ui.dp(this, 6), Ui.dp(this, 6), Ui.dp(this, 6))
            val img = ImageView(this)
            img.layoutParams = LinearLayout.LayoutParams(Ui.dp(this, 74), Ui.dp(this, 44))
            img.scaleType = ImageView.ScaleType.CENTER_CROP
            val thumbFile = File(projectDir, "thumbnails/" + p.thumb)
            if (thumbFile.exists()) {
                val bm = BitmapFactory.decodeFile(thumbFile.absolutePath)
                if (bm != null) img.setImageBitmap(bm)
            } else {
                img.setBackgroundColor(Color.argb(255, 45, 54, 66))
            }
            chip.addView(img)
            val label = Ui.small(this, p.name)
            label.setTextColor(Ui.TEXT)
            chip.addView(label)
            chip.setOnClickListener {
                stopPlayback()
                synchronized(camera) { camera.applyPose(p) }
            }
            chip.setOnLongClickListener {
                poseMenu(i)
                true
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
            )
            lp.setMargins(0, Ui.dp(this, 4), Ui.dp(this, 8), 0)
            poseStrip.addView(chip, lp)
        }
    }

    private fun poseMenu(index: Int) {
        val p = poses[index]
        val items = arrayOf("Rename", "Duplicate", "Move left", "Move right", "Delete")
        AlertDialog.Builder(this)
            .setTitle(p.name)
            .setItems(items) { _, which ->
                when (which) {
                    0 -> renamePose(index)
                    1 -> {
                        val copy = SavedPose.fromJson(p.toJson())
                        copy.name = p.name + " copy"
                        copy.created = System.currentTimeMillis()
                        poses.add(index + 1, copy)
                        savePoses(); refreshPoseStrip(); refreshPoseMarkers()
                    }
                    2 -> if (index > 0) {
                        poses.add(index - 1, poses.removeAt(index))
                        savePoses(); refreshPoseStrip()
                    }
                    3 -> if (index < poses.size - 1) {
                        poses.add(index + 1, poses.removeAt(index))
                        savePoses(); refreshPoseStrip()
                    }
                    4 -> {
                        val removed = poses.removeAt(index)
                        File(projectDir, "thumbnails/" + removed.thumb).delete()
                        savePoses(); refreshPoseStrip(); refreshPoseMarkers()
                    }
                }
            }
            .show()
    }

    private fun renamePose(index: Int) {
        val input = EditText(this)
        input.setText(poses[index].name)
        input.setTextColor(Ui.TEXT)
        AlertDialog.Builder(this)
            .setTitle("Rename pose")
            .setView(input)
            .setPositiveButton("Save") { _, _ ->
                val v = input.text.toString().trim()
                if (v.isNotEmpty()) {
                    poses[index].name = v
                    savePoses()
                    refreshPoseStrip()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    // --- camera path -------------------------------------------------------

    private fun playPathDialog() {
        if (poses.size < 2) {
            Ui.toast(this, "Save at least two poses to build a path")
            return
        }
        val options = arrayOf("Smooth, 2 s per step", "Smooth, 4 s per step", "Linear, 3 s per step", "Loop, smooth 3 s")
        AlertDialog.Builder(this)
            .setTitle("Play camera path")
            .setItems(options) { _, which ->
                when (which) {
                    0 -> { path.smooth = true; path.segmentMs = 2000; path.loop = false }
                    1 -> { path.smooth = true; path.segmentMs = 4000; path.loop = false }
                    2 -> { path.smooth = false; path.segmentMs = 3000; path.loop = false }
                    3 -> { path.smooth = true; path.segmentMs = 3000; path.loop = true }
                }
                startPlayback()
            }
            .show()
    }

    private fun startPlayback() {
        stopPlayback()
        path.start(ArrayList(poses))
        val tick = object : Runnable {
            override fun run() {
                if (!path.update()) {
                    stopPlayback()
                    return
                }
                synchronized(camera) {
                    camera.poseMode = true
                    camera.poseX = path.outX; camera.poseY = path.outY; camera.poseZ = path.outZ
                    System.arraycopy(path.outQuat, 0, camera.poseQuat, 0, 4)
                    camera.fov = path.outFov
                    camera.targetX = path.outTargetX
                    camera.targetY = path.outTargetY
                    camera.targetZ = path.outTargetZ
                    camera.dist = path.outDist
                    camera.yaw = path.outYaw
                    camera.pitch = path.outPitch
                }
                ui.postDelayed(this, 16)
            }
        }
        playbackTicker = tick
        ui.post(tick)
    }

    private fun stopPlayback() {
        playbackTicker?.let { ui.removeCallbacks(it) }
        playbackTicker = null
        if (path.playing) path.stop()
        synchronized(camera) { camera.syncOrbitFromPose() }
    }

    // --- display and export ------------------------------------------------

    private fun displayDialog() {
        val r = renderer ?: return
        val hasMesh = mesh != null
        val hasSplats = splats != null
        val items = arrayOf(
            "View as… (" + modeName(r.displayMode) + ")",
            if (hasMesh) "Rebuild surface mesh" else "Build surface mesh",
            if (hasSplats) "Rebuild Gaussian splats" else "Build Gaussian splats",
            "Refine splats from photos",
            if (points?.normals == null) "Add surface normals" else "Surface normals ready",
            "Remove stray points",
            "Tighten drifted surfaces",
            if (r.showGrid) "Hide floor grid" else "Show floor grid",
            if (r.showTrajectory) "Hide capture path" else "Show capture path",
            "Bigger points",
            "Smaller points"
        )
        AlertDialog.Builder(this)
            .setTitle("Display")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> viewAsDialog()
                    1 -> buildSurfaceDialog()
                    2 -> buildSplatsDialog()
                    3 -> refineDialog()
                    4 -> if (points?.normals == null) {
                        estimateNormals()
                    } else {
                        Ui.toast(this, "Normals are already estimated for this capture")
                    }
                    5 -> cleanupDialog()
                    6 -> tightenDialog()
                    7 -> r.showGrid = !r.showGrid
                    8 -> r.showTrajectory = !r.showTrajectory
                    9 -> {
                        r.pointSizeScale = (r.pointSizeScale * 1.3f).coerceAtMost(4f)
                        r.splatSizeScale = (r.splatSizeScale * 1.15f).coerceAtMost(3f)
                    }
                    10 -> {
                        r.pointSizeScale = (r.pointSizeScale / 1.3f).coerceAtLeast(0.3f)
                        r.splatSizeScale = (r.splatSizeScale / 1.15f).coerceAtLeast(0.4f)
                    }
                }
            }
            .show()
    }

    private fun modeName(mode: Int): String = when (mode) {
        0 -> "points"
        1 -> "surface"
        2 -> "surface and points"
        else -> "splats"
    }

    private fun viewAsDialog() {
        val r = renderer ?: return
        val labels = ArrayList<String>()
        val modes = ArrayList<Int>()
        labels.add("Point cloud"); modes.add(0)
        if (mesh != null) {
            labels.add("Surface mesh"); modes.add(1)
            labels.add("Surface and points"); modes.add(2)
        }
        if (splats != null) {
            labels.add("Gaussian splats"); modes.add(3)
        }
        AlertDialog.Builder(this)
            .setTitle("View as")
            .setItems(labels.toTypedArray()) { _, which ->
                r.displayMode = modes[which]
            }
            .show()
    }

    private fun refineDialog() {
        if (splats == null) {
            Ui.toast(this, "Build Gaussian splats first")
            return
        }
        if (!File(projectDir, "cameras/keyframes.json").exists()) {
            AlertDialog.Builder(this)
                .setTitle("No photos stored")
                .setMessage(
                    "Refinement compares the splats against the small photos taken during " +
                        "capture, and this project has none. Captures made from this version " +
                        "onwards store them automatically."
                )
                .setPositiveButton("Close", null)
                .show()
            return
        }
        val options = arrayOf(
            "Quick  ·  6 photos, 8 passes",
            "Standard  ·  10 photos, 14 passes",
            "Thorough  ·  16 photos, 24 passes"
        )
        AlertDialog.Builder(this)
            .setTitle("Refine splats from photos")
            .setItems(options) { _, which ->
                val views = when (which) {
                    0 -> 6
                    1 -> 10
                    else -> 16
                }
                val passes = when (which) {
                    0 -> 8
                    1 -> 14
                    else -> 24
                }
                refineSplats(views, passes)
            }
            .show()
    }

    private fun refineSplats(views: Int, passes: Int) {
        val cloud = splats ?: return
        val progress = TextView(this)
        progress.setTextColor(Ui.TEXT)
        progress.setPadding(Ui.dp(this, 24), Ui.dp(this, 20), Ui.dp(this, 24), 0)
        progress.text = "Loading photos…"
        val dialog = AlertDialog.Builder(this)
            .setTitle("Refining")
            .setView(progress)
            .setCancelable(false)
            .create()
        dialog.show()

        Thread({
            val started = System.currentTimeMillis()
            var result: SplatRefiner.Result? = null
            var error: String? = null
            try {
                val frames = Keyframes.load(projectDir, views)
                if (frames.isEmpty()) {
                    error = "No usable photos were found in this project"
                } else {
                    ui.post { progress.text = "Refining against " + frames.size + " photos…" }
                    result = SplatRefiner.refine(cloud, frames, passes) { line ->
                        ui.post { progress.text = line }
                    }
                    if (result != null) Store.writeSplats(projectDir, cloud)
                }
            } catch (t: Throwable) {
                error = t.javaClass.simpleName + " " + (t.message ?: "")
                Diag.note("Refinement failed: " + error)
            }
            val r = result
            val e = error
            val seconds = (System.currentTimeMillis() - started) / 1000f
            ui.post {
                dialog.dismiss()
                if (r == null) {
                    AlertDialog.Builder(this)
                        .setTitle("Refinement did not run")
                        .setMessage(e ?: "Nothing to refine against")
                        .setPositiveButton("Close", null)
                        .show()
                    return@post
                }
                renderer?.setSplats(cloud)
                renderer?.displayMode = 3
                val reduction = if (r.startLoss > 0f) 100f * (r.startLoss - r.endLoss) / r.startLoss else 0f
                AlertDialog.Builder(this)
                    .setTitle("Refined")
                    .setMessage(
                        r.frames.toString() + " photos, " + r.iterations + " passes in " +
                            String.format("%.0f", seconds) + " s\n\n" +
                            "Photometric error " + String.format("%.5f", r.startLoss) +
                            " to " + String.format("%.5f", r.endLoss) +
                            "  (" + String.format("%.0f", reduction) + "% better)"
                    )
                    .setPositiveButton("Close", null)
                    .show()
            }
        }, "refiner").start()
    }

    private fun buildSplatsDialog() {
        val options = arrayOf(
            "Sharp  ·  crisp, may show gaps",
            "Balanced  ·  recommended",
            "Soft  ·  smooth, blurrier"
        )
        AlertDialog.Builder(this)
            .setTitle("Splat sharpness")
            .setItems(options) { _, which ->
                val sharpness = when (which) {
                    0 -> 0.18f
                    1 -> 0.26f
                    else -> 0.38f
                }
                splatBudgetDialog(sharpness)
            }
            .show()
    }

    private fun splatBudgetDialog(sharpness: Float) {
        val options = arrayOf(
            "Fast  ·  up to 120k splats",
            "Balanced  ·  up to 250k splats",
            "Dense  ·  up to 400k splats, needs memory"
        )
        AlertDialog.Builder(this)
            .setTitle("How many splats")
            .setItems(options) { _, which ->
                val budget = when (which) {
                    0 -> 120_000
                    1 -> 250_000
                    else -> 400_000
                }
                buildSplats(budget, sharpness)
            }
            .show()
    }

    private fun buildSplats(budget: Int, sharpness: Float) {
        val p = points ?: return
        val m = meta ?: return
        val progress = TextView(this)
        progress.setTextColor(Ui.TEXT)
        progress.setPadding(Ui.dp(this, 24), Ui.dp(this, 20), Ui.dp(this, 24), 0)
        progress.text = "Preparing…"
        val dialog = AlertDialog.Builder(this)
            .setTitle("Fitting Gaussians")
            .setView(progress)
            .setCancelable(false)
            .create()
        dialog.show()

        Thread({
            val started = System.currentTimeMillis()
            var built: GaussianCloud? = null
            var error: String? = null
            try {
                val spacing = if (m.voxelSize > 0.001f) m.voxelSize else 0.025f
                built = Gaussians.build(p, spacing, budget, sharpness) { line ->
                    ui.post { progress.text = line }
                }
                if (built != null) Store.writeSplats(projectDir, built)
            } catch (t: Throwable) {
                error = t.javaClass.simpleName + " " + (t.message ?: "")
                Diag.note("Splat build failed: " + error)
            }
            val result = built
            val e = error
            val seconds = (System.currentTimeMillis() - started) / 1000f
            ui.post {
                dialog.dismiss()
                if (result == null) {
                    AlertDialog.Builder(this)
                        .setTitle("No splats built")
                        .setMessage(e ?: "The cloud was too sparse to fit Gaussians.")
                        .setPositiveButton("Close", null)
                        .show()
                    return@post
                }
                splats = result
                renderer?.setSplats(result)
                renderer?.displayMode = 3
                Ui.toast(
                    this,
                    fmt(result.count) + " splats in " + String.format("%.1f", seconds) + " s"
                )
            }
        }, "splatter").start()
    }

    private fun buildSurfaceDialog() {
        val options = arrayOf(
            "Coarse  ·  5 cm, smoothest",
            "Medium  ·  3.5 cm, recommended",
            "Fine  ·  2.5 cm, most detail",
            "Ultra  ·  1.8 cm, slowest"
        )
        AlertDialog.Builder(this)
            .setTitle("Build surface")
            .setItems(options) { _, which ->
                val cell = when (which) {
                    0 -> 0.05f
                    1 -> 0.035f
                    2 -> 0.025f
                    else -> 0.018f
                }
                val smoothing = when (which) {
                    0 -> 3
                    1 -> 2
                    else -> 1
                }
                buildSurface(cell, smoothing)
            }
            .show()
    }

    private fun buildSurface(cell: Float, passes: Int) {
        val p = points ?: return
        val progress = TextView(this)
        progress.setTextColor(Ui.TEXT)
        progress.setPadding(Ui.dp(this, 24), Ui.dp(this, 20), Ui.dp(this, 24), 0)
        progress.text = "Preparing…"
        val dialog = AlertDialog.Builder(this)
            .setTitle("Building surface")
            .setView(progress)
            .setCancelable(false)
            .create()
        dialog.show()

        Thread({
            val started = System.currentTimeMillis()
            var built: Mesh? = null
            var error: String? = null
            try {
                val normals = p.normals
                built = if (normals != null) {
                    // Signed distance: places vertices at the true zero crossing rather
                    // than snapping them to whichever cells happened to be occupied.
                    Mesher.buildSigned(p, normals, cell, passes) { line ->
                        ui.post { progress.text = line }
                    }
                } else {
                    Mesher.build(p, cell, maxOf(1, passes - 1), 0.35f) { line ->
                        ui.post { progress.text = line }
                    }
                }
                if (built != null) Store.writeMesh(projectDir, built)
            } catch (t: Throwable) {
                error = t.javaClass.simpleName + " " + (t.message ?: "")
                Diag.note("Surface build failed: " + error)
            }
            val result = built
            val e = error
            val seconds = (System.currentTimeMillis() - started) / 1000f
            ui.post {
                dialog.dismiss()
                if (result == null) {
                    AlertDialog.Builder(this)
                        .setTitle("No surface built")
                        .setMessage(
                            e ?: "The cloud was too sparse at this setting. Try a coarser setting."
                        )
                        .setPositiveButton("Close", null)
                        .show()
                    return@post
                }
                mesh = result
                renderer?.setMesh(result)
                renderer?.displayMode = 1
                Ui.toast(
                    this,
                    "Surface ready: " + fmt(result.triangleCount) + " triangles in " +
                        String.format("%.1f", seconds) + " s"
                )
            }
        }, "mesher").start()
    }

    /** Older captures have no stored normals; this adds them in place. */
    private fun estimateNormals() {
        val p = points ?: return
        val m = meta ?: return
        val progress = TextView(this)
        progress.setTextColor(Ui.TEXT)
        progress.setPadding(Ui.dp(this, 24), Ui.dp(this, 20), Ui.dp(this, 24), 0)
        progress.text = "Starting…"
        val dialog = AlertDialog.Builder(this)
            .setTitle("Estimating normals")
            .setView(progress)
            .setCancelable(false)
            .create()
        dialog.show()
        Thread({
            var error: String? = null
            try {
                val spacing = if (m.voxelSize > 0.001f) m.voxelSize else 0.025f
                val result = Normals.estimate(p, spacing, trajectory) { line ->
                    ui.post { progress.text = line }
                }
                p.normals = result.first
                Store.writePoints(projectDir, p.data, p.count, m.voxelSize, result.first)
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
                Diag.note("Normal estimation failed: " + error)
            }
            val e = error
            ui.post {
                dialog.dismiss()
                if (e != null) Ui.toast(this, "Failed: " + e)
                else Ui.toast(this, "Normals added — rebuild the surface for a sharper result")
            }
        }, "normals").start()
    }

    private fun tightenDialog() {
        AlertDialog.Builder(this)
            .setTitle("Tighten drifted surfaces")
            .setMessage(
                "Tracking drift can write the same wall twice, a few centimetres apart, " +
                    "which looks scattered and doubled. This pulls each surface back into " +
                    "one thin sheet. Takes up to a minute on a large capture."
            )
            .setPositiveButton("Standard") { _, _ -> runTighten(0.07f, 2, 0.75f) }
            .setNeutralButton("Strong") { _, _ -> runTighten(0.08f, 3, 0.8f) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun runTighten(radius: Float, iterations: Int, strength: Float) {
        val current = points ?: return
        val progress = TextView(this)
        progress.setTextColor(Ui.TEXT)
        progress.setPadding(Ui.dp(this, 24), Ui.dp(this, 20), Ui.dp(this, 24), 0)
        progress.text = "Fitting local surfaces…"
        val dialog = AlertDialog.Builder(this)
            .setTitle("Tightening")
            .setView(progress)
            .setCancelable(false)
            .create()
        dialog.show()
        Thread({
            val t0 = System.currentTimeMillis()
            var result: PointData? = null
            var error: String? = null
            try {
                result = Cleanup.tighten(current, radius, iterations, strength)
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
                Diag.note("Tighten failed: " + error)
            }
            val res = result
            val e = error
            val seconds = (System.currentTimeMillis() - t0) / 1000f
            ui.post {
                dialog.dismiss()
                if (res == null) {
                    Ui.toast(this, "Tightening failed: " + (e ?: ""))
                    return@post
                }
                points = res
                renderer?.replacePoints(res)
                updateStats(res.count)
                AlertDialog.Builder(this)
                    .setTitle("Surfaces tightened")
                    .setMessage(
                        "Done in " + String.format("%.0f", seconds) + " s. Rebuild the " +
                            "surface mesh and splats to see the full benefit. Save this " +
                            "to the project, or keep it in the viewer only?"
                    )
                    .setPositiveButton("Save") { _, _ -> saveCleaned(res) }
                    .setNegativeButton("View only", null)
                    .show()
            }
        }, "tighten").start()
    }

    private fun cleanupDialog() {
        val strengths = arrayOf("Light", "Medium", "Strong")
        AlertDialog.Builder(this)
            .setTitle("Remove stray points")
            .setItems(strengths) { _, which ->
                val minNeighbourhood = when (which) {
                    0 -> 4
                    1 -> 10
                    else -> 20
                }
                runCleanup(minNeighbourhood)
            }
            .show()
    }

    private fun runCleanup(minNeighbourhood: Int) {
        val current = points ?: return
        Ui.toast(this, "Cleaning up…")
        Thread({
            val cleaned = try {
                Cleanup.densityFilter(
                    current,
                    ((meta?.voxelSize ?: 0.025f) * 2.4f).coerceAtLeast(0.04f),
                    minNeighbourhood
                )
            } catch (t: Throwable) {
                Diag.note("Cleanup failed: " + (t.message ?: ""))
                null
            }
            ui.post {
                if (cleaned == null) {
                    Ui.toast(this, "Cleanup failed")
                    return@post
                }
                if (cleaned.count == 0) {
                    Ui.toast(this, "That strength would remove everything — nothing changed")
                    return@post
                }
                val removed = current.count - cleaned.count
                points = cleaned
                renderer?.replacePoints(cleaned)
                updateStats(cleaned.count)
                AlertDialog.Builder(this)
                    .setTitle("Removed " + fmt(removed) + " points")
                    .setMessage(
                        fmt(cleaned.count) + " of " + fmt(current.count) +
                            " points remain. Save this to the project, or keep it in the viewer only?"
                    )
                    .setPositiveButton("Save") { _, _ -> saveCleaned(cleaned) }
                    .setNegativeButton("View only", null)
                    .show()
            }
        }, "cleanup").start()
    }

    private fun saveCleaned(cleaned: PointData) {
        val m = meta ?: return
        Thread({
            var error: String? = null
            try {
                Store.writePoints(projectDir, cleaned.data, cleaned.count, m.voxelSize)
                m.pointCount = cleaned.count
                Store.saveMeta(projectDir, m)
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
            }
            val e = error
            ui.post {
                if (e != null) Ui.toast(this, "Save failed: " + e)
                else Ui.toast(this, "Saved")
            }
        }, "save-cleaned").start()
    }

    private fun exportDialog() {
        val p = points ?: return
        val m = meta ?: return
        val theMesh = mesh
        val theSplats = splats
        val labels = ArrayList<String>()
        val codes = ArrayList<Int>()
        if (theMesh != null) {
            labels.add("Surface mesh (.glb)"); codes.add(0)
            labels.add("Surface mesh (.obj)"); codes.add(1)
            labels.add("Surface mesh (.ply)"); codes.add(2)
        }
        if (theSplats != null) {
            labels.add("Gaussian splats (.ply)"); codes.add(7)
        }
        labels.add("Point cloud (.ply)"); codes.add(3)
        labels.add("Point cloud (.obj)"); codes.add(4)
        labels.add("Point cloud (.glb)"); codes.add(5)
        labels.add("Project package (.capture3d)"); codes.add(6)
        val items = labels.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Export")
            .setItems(items) { _, whichRaw ->
                val which = codes[whichRaw]
                Ui.toast(this, "Writing export…")
                Thread({
                    var file: File? = null
                    var error: String? = null
                    try {
                        val objStride = if (p.count > 600_000) (p.count / 600_000) + 1 else 1
                        file = when (which) {
                            0 -> Exporters.exportMesh(theMesh!!, cacheDir, m.name, "glb")
                            1 -> Exporters.exportMesh(theMesh!!, cacheDir, m.name, "obj")
                            2 -> Exporters.exportMesh(theMesh!!, cacheDir, m.name, "ply")
                            3 -> Exporters.exportPly(p, cacheDir, m.name, 1)
                            4 -> Exporters.exportObj(p, cacheDir, m.name, objStride)
                            5 -> Exporters.exportGlb(p, cacheDir, m.name, 1)
                            7 -> Exporters.exportSplats(theSplats!!, cacheDir, m.name)
                            else -> Exporters.exportPackage(projectDir, cacheDir, m.name)
                        }
                    } catch (t: Throwable) {
                        error = t.message ?: t.javaClass.simpleName
                        Diag.note("Export failed: " + error)
                    }
                    val f = file
                    val e = error
                    ui.post {
                        if (f == null || e != null) {
                            AlertDialog.Builder(this)
                                .setTitle("Export failed")
                                .setMessage(e ?: "Unknown error")
                                .setPositiveButton("Close", null)
                                .show()
                        } else {
                            deliver(f)
                        }
                    }
                }, "export").start()
            }
            .show()
    }

    /** Exports are useless if they only ever reach the share sheet, so offer a real file too. */
    private fun deliver(file: File) {
        val sizeMb = file.length() / (1024f * 1024f)
        AlertDialog.Builder(this)
            .setTitle(file.name)
            .setMessage(String.format("%.1f MB ready.", sizeMb))
            .setPositiveButton("Save to device") { _, _ -> saveToDevice(file) }
            .setNegativeButton("Share") { _, _ -> share(file) }
            .setNeutralButton("Cancel", null)
            .show()
    }

    private fun saveToDevice(file: File) {
        pendingSave = file
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT)
        intent.addCategory(Intent.CATEGORY_OPENABLE)
        intent.type = "application/octet-stream"
        intent.putExtra(Intent.EXTRA_TITLE, file.name)
        try {
            startActivityForResult(intent, 300)
        } catch (e: Exception) {
            Ui.toast(this, "No file manager available")
            pendingSave = null
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 300) return
        val source = pendingSave
        pendingSave = null
        if (resultCode != RESULT_OK || source == null) return
        val uri = data?.data ?: return
        Thread({
            var error: String? = null
            try {
                val out = contentResolver.openOutputStream(uri)
                if (out == null) {
                    error = "Could not open the destination"
                } else {
                    out.use { stream ->
                        val input = java.io.BufferedInputStream(java.io.FileInputStream(source), 1 shl 16)
                        input.use { src ->
                            val buf = ByteArray(1 shl 16)
                            while (true) {
                                val n = src.read(buf)
                                if (n <= 0) break
                                stream.write(buf, 0, n)
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
            }
            val e = error
            ui.post {
                if (e != null) Ui.toast(this, "Save failed: " + e)
                else Ui.toast(this, "Saved " + source.name)
            }
        }, "save-to-device").start()
    }

    private fun share(file: File) {
        try {
            val uri = FileProvider.getUriForFile(this, "com.vibeforge.capture3d.files", file)
            val send = Intent(Intent.ACTION_SEND)
            send.type = "application/octet-stream"
            send.putExtra(Intent.EXTRA_STREAM, uri)
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            startActivity(Intent.createChooser(send, "Share " + file.name))
        } catch (e: Exception) {
            AlertDialog.Builder(this)
                .setTitle("Could not share the file")
                .setMessage((e.message ?: "") + "\nIt is saved at " + file.absolutePath)
                .setPositiveButton("Close", null)
                .show()
        }
    }

    // --- stats -------------------------------------------------------------

    private fun updateStats(rendered: Int) {
        val m = meta ?: return
        val p = points ?: return
        val seconds = m.durationMs / 1000
        val time = String.format("%02d:%02d", seconds / 60, seconds % 60)
        val sizeX = p.highX - p.lowX
        val sizeZ = p.highZ - p.lowZ
        statsText.text = "Points " + fmt(p.count) + " · drawn " + fmt(rendered) +
            "\nArea " + String.format("%.1f", m.areaM2) + " m² · extent " +
            String.format("%.1f", sizeX) + " × " + String.format("%.1f", sizeZ) + " m" +
            "\nCapture " + time + " · " + m.keyframes + " keyframes · " + m.depthMode +
            (mesh?.let { "\nSurface " + fmt(it.triangleCount) + " triangles" } ?: "") +
            (splats?.let { " · " + fmt(it.count) + " splats" } ?: "")
    }

    private fun fmt(n: Int): String {
        if (n < 1000) return n.toString()
        if (n < 1_000_000) return String.format("%.1fk", n / 1000f)
        return String.format("%.2fM", n / 1_000_000f)
    }

    override fun onPause() {
        super.onPause()
        stopPlayback()
        glView?.onPause()
    }

    override fun onResume() {
        super.onResume()
        glView?.onResume()
    }
}
