package com.vibeforge.capture3d

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Session
import java.io.File

class CaptureActivity : Activity(), CaptureRenderer.Callbacks {

    private lateinit var glView: GLSurfaceView
    private lateinit var renderer: CaptureRenderer
    private lateinit var rec: Reconstructor
    private lateinit var quality: Quality

    private var session: Session? = null
    private var installRequested = false
    private var permissionRequested = false
    private var batterySaver = false
    private var preferSmooth = false
    @Volatile private var latestStats: CaptureStats? = null

    private lateinit var projectDir: File
    private lateinit var meta: ProjectMeta

    private val ui = Handler(Looper.getMainLooper())
    private var startedAt = 0L
    private var finishing = false
    private var autosaveRunning = false
    private var failed = false
    private val saving = java.util.concurrent.atomic.AtomicBoolean(false)

    private lateinit var trackingLine: TextView
    private lateinit var depthLine: TextView
    private lateinit var pointsLine: TextView
    private lateinit var guidanceLine: TextView
    private lateinit var diagLine: TextView
    private lateinit var busyLine: TextView
    private lateinit var pauseButton: android.widget.Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Crash.install(this)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val id = intent.getStringExtra("projectId")
        if (id == null) {
            fail("No project was passed to the capture screen")
            return
        }
        projectDir = Store.dir(this, id)
        val loaded = Store.loadMeta(projectDir)
        if (loaded == null) {
            fail("The project could not be opened")
            return
        }
        meta = loaded
        quality = Quality.byName(meta.quality)
        batterySaver = intent.getBooleanExtra("batterySaver", false)
        preferSmooth = intent.getStringExtra("depthSource") == "smooth"

        rec = Reconstructor(quality, batterySaver)
        rec.start()
        renderer = CaptureRenderer(rec, quality, batterySaver, this)

        glView = GLSurfaceView(this)
        glView.preserveEGLContextOnPause = true
        glView.setEGLContextClientVersion(2)
        glView.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        glView.setRenderer(renderer)
        glView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        val root = FrameLayout(this)
        root.setBackgroundColor(Ui.BG)
        root.addView(glView)
        root.addView(buildOverlay())
        setContentView(root)

        startedAt = System.currentTimeMillis()
        startAutosave()
    }

    private fun buildOverlay(): View {
        val wrap = Ui.column(this)
        wrap.setPadding(Ui.dp(this, 16), Ui.dp(this, 32), Ui.dp(this, 16), Ui.dp(this, 20))

        val panel = Ui.card(this)
        panel.background = Ui.rounded(Color.argb(190, 12, 15, 20), 14f, this)
        panel.addView(Ui.label(this, "CAPTURING · " + quality.label.uppercase()))
        trackingLine = Ui.body(this, "Tracking: starting")
        depthLine = Ui.body(this, "Depth: checking")
        pointsLine = Ui.body(this, "Points: 0")
        guidanceLine = Ui.body(this, "Point the camera at the scene")
        guidanceLine.setTextColor(Ui.ACCENT)
        panel.addView(trackingLine)
        panel.addView(depthLine)
        panel.addView(pointsLine)
        panel.addView(Ui.spacer(this, 6))
        panel.addView(guidanceLine)
        diagLine = Ui.small(this, "Tap this panel for capture diagnostics")
        panel.addView(diagLine)
        panel.setOnClickListener { showDiagnostics() }
        wrap.addView(panel)

        val spacer = View(this)
        wrap.addView(spacer, LinearLayout.LayoutParams(1, 0, 1f))

        busyLine = Ui.body(this, "")
        busyLine.setTextColor(Ui.WARN)
        busyLine.gravity = Gravity.CENTER
        wrap.addView(busyLine)

        pauseButton = Ui.button(this, "Pause", false) { togglePause() }
        val finishButton = Ui.button(this, "Finish capture", true) { finishCapture() }
        wrap.addView(Ui.weightedRow(this, pauseButton, finishButton))
        return wrap
    }

    private fun togglePause() {
        renderer.integrating = !renderer.integrating
        pauseButton.text = if (renderer.integrating) "Pause" else "Resume"
        if (!renderer.integrating) guidanceLine.text = "Paused — nothing is being added"
    }

    // --- ARCore lifecycle --------------------------------------------------

    override fun onResume() {
        super.onResume()
        if (finishing || failed) return
        if (session == null && !startSession()) return
        try {
            session?.resume()
        } catch (e: Exception) {
            fail("The camera could not be started: " + (e.message ?: e.javaClass.simpleName))
            return
        }
        glView.onResume()
        renderer.onDisplayChanged(displayRotation(), glView.width.coerceAtLeast(1), glView.height.coerceAtLeast(1))
    }

    override fun onPause() {
        super.onPause()
        if (!ready()) return
        glView.onPause()
        session?.pause()
        saveSnapshot(false)
    }

    override fun onDestroy() {
        super.onDestroy()
        if (ready()) rec.stop()
        session?.close()
        session = null
    }

    /** False when onCreate bailed out before the capture pipeline existed. */
    private fun ready(): Boolean = this::glView.isInitialized && this::rec.isInitialized

    private fun displayRotation(): Int {
        return if (Build.VERSION.SDK_INT >= 30) {
            display?.rotation ?: 0
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
    }

    /** Returns true when a session is ready to resume. */
    private fun startSession(): Boolean {
        try {
            when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                    installRequested = true
                    return false
                }
                ArCoreApk.InstallStatus.INSTALLED -> {}
            }
        } catch (e: Exception) {
            fail("ARCore is not available on this device: " + (e.message ?: e.javaClass.simpleName))
            return false
        }

        if (checkSelfPermission(android.Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            if (!permissionRequested) {
                permissionRequested = true
                requestPermissions(arrayOf(android.Manifest.permission.CAMERA), 100)
            }
            return false
        }

        return try {
            val s = Session(this)
            val config = s.config
            val rawSupported = s.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY)
            val auto = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
            val raw = rawSupported && !preferSmooth
            when {
                raw -> {
                    config.depthMode = Config.DepthMode.RAW_DEPTH_ONLY
                    renderer.depthKind = DepthKind.RAW
                    meta.depthMode = "RAW_DEPTH_ONLY"
                }
                auto -> {
                    config.depthMode = Config.DepthMode.AUTOMATIC
                    renderer.depthKind = DepthKind.SMOOTH
                    meta.depthMode = "AUTOMATIC"
                }
                else -> {
                    config.depthMode = Config.DepthMode.DISABLED
                    renderer.depthKind = DepthKind.NONE
                    meta.depthMode = "NONE"
                }
            }
            config.focusMode = Config.FocusMode.AUTO
            config.lightEstimationMode = Config.LightEstimationMode.DISABLED
            config.planeFindingMode = Config.PlaneFindingMode.DISABLED
            config.updateMode = Config.UpdateMode.BLOCKING
            s.configure(config)
            session = s
            renderer.session = s
            true
        } catch (e: Exception) {
            fail("Could not start ARCore: " + (e.message ?: e.javaClass.simpleName))
            false
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            if (session == null && startSession()) {
                try {
                    session?.resume()
                    glView.onResume()
                } catch (e: Exception) {
                    fail("The camera could not be started: " + (e.message ?: ""))
                }
            }
        } else {
            fail("Capture needs camera access. Grant it in Settings and open the capture again.")
        }
    }

    // --- stats callbacks ---------------------------------------------------

    override fun onStats(stats: CaptureStats) {
        val tracking = stats.tracking
        val good = stats.trackingGood
        val depth = stats.depthMode
        val points = stats.points
        val area = stats.areaM2
        val keyframes = stats.keyframes
        val guidance = stats.guidance
        val dropped = stats.dropped
        val sampled = stats.sampled
        val valid = stats.valid
        val rejConf = stats.rejConf
        val rejZero = stats.rejZero
        val rejEdge = stats.rejEdge
        val depthW = stats.depthW
        val depthH = stats.depthH
        latestStats = stats
        ui.post {
            if (finishing) return@post
            trackingLine.text = "Tracking: $tracking"
            trackingLine.setTextColor(if (good) Ui.GOOD else Ui.BAD)
            depthLine.text = "Depth: $depth · keyframes $keyframes" + if (dropped > 0) " · $dropped skipped" else ""
            pointsLine.text = "Points: " + format(points) + " · " + String.format("%.1f", area) + " m²"
            guidanceLine.text = guidance
            diagLine.text = if (sampled == 0) {
                "No depth frame integrated yet · tap for details"
            } else {
                depthW.toString() + "x" + depthH + " · kept " + valid + "/" + sampled +
                    " · empty " + rejZero + " · conf " + rejConf + " · edge " + rejEdge
            }
        }
    }

    private fun showDiagnostics() {
        val stats = latestStats
        val body = stats?.diagnostics() ?: ("Nothing measured yet.\n\n" + Diag.dump())
        AlertDialog.Builder(this)
            .setTitle("Capture diagnostics")
            .setMessage(body)
            .setPositiveButton("Close", null)
            .show()
    }

    override fun onPreviewReady(bitmap: Bitmap?) {
        if (bitmap != null) {
            try {
                Store.saveJpeg(Store.previewFile(projectDir), bitmap, 85)
            } catch (e: Exception) {
                Diag.note("Preview save failed: " + (e.message ?: ""))
            }
            bitmap.recycle()
        }
        ui.post { completeSave() }
    }

    // --- saving ------------------------------------------------------------

    private fun startAutosave() {
        if (autosaveRunning) return
        autosaveRunning = true
        ui.postDelayed(object : Runnable {
            override fun run() {
                if (finishing || isFinishing) return
                saveSnapshot(false)
                ui.postDelayed(this, 25_000)
            }
        }, 25_000)
    }

    /** Writes the current reconstruction. Runs off the main thread. */
    private fun saveSnapshot(complete: Boolean) {
        if (rec.map.size == 0) return
        if (!saving.compareAndSet(false, true)) return
        val duration = System.currentTimeMillis() - startedAt
        val keyframes = renderer.keyframeCount()
        val trajectory = renderer.trajectorySnapshot()
        Thread({
            try {
                val snap = rec.fullSnapshot()
                Store.writePoints(projectDir, snap.first, snap.second, quality.voxelSize)
                Store.writeTrajectory(projectDir, trajectory)
                meta.pointCount = snap.second
                meta.areaM2 = rec.map.areaM2()
                meta.durationMs = duration
                meta.keyframes = keyframes
                meta.voxelSize = quality.voxelSize
                meta.complete = complete
                Store.saveMeta(projectDir, meta)
            } catch (t: Throwable) {
                Diag.note("Autosave failed: " + (t.message ?: t.javaClass.simpleName))
            } finally {
                saving.set(false)
            }
        }, "autosave").start()
    }

    private fun finishCapture() {
        if (finishing) return
        if (rec.map.size == 0) {
            AlertDialog.Builder(this)
                .setTitle("Nothing captured yet")
                .setMessage(
                    "No geometry has been reconstructed.\n\n" +
                        (latestStats?.diagnostics() ?: Diag.dump())
                )
                .setPositiveButton("Keep scanning", null)
                .setNegativeButton("Discard") { _, _ ->
                    Store.delete(this, meta.id)
                    finish()
                }
                .show()
            return
        }
        finishing = true
        renderer.integrating = false
        renderer.finished = true
        busyLine.text = "Saving capture…"
        guidanceLine.text = "Hold still for the preview image"
        renderer.requestPreview()
        // If the GL thread cannot deliver a preview, save anyway.
        ui.postDelayed({ if (finishing) completeSave() }, 2500)
    }

    private var saveStarted = false

    private fun completeSave() {
        if (saveStarted) return
        saveStarted = true
        busyLine.text = "Saving capture…"
        val duration = System.currentTimeMillis() - startedAt
        val keyframes = renderer.keyframeCount()
        val trajectory = renderer.trajectorySnapshot()
        Thread({
            var error: String? = null
            try {
                while (!saving.compareAndSet(false, true)) Thread.sleep(50)
                rec.stop()
                val snap = rec.fullSnapshot()
                // A light pass removes the halo of isolated points around edges and
                // reflective surfaces. The viewer offers stronger passes.
                val raw = PointData(snap.first, snap.second)
                raw.computeBounds()
                val cell = (quality.voxelSize * 2.4f).coerceAtLeast(0.04f)
                val cleaned = Cleanup.densityFilter(raw, cell, 4)
                // Oriented normals are computed once here and travel with the cloud,
                // because the surface builder, the splat fitter and every external tool
                // all produce better results with them than without.
                val normals = Normals.estimate(
                    cleaned, quality.voxelSize, trajectory
                ) { }.first
                Store.writePoints(
                    projectDir, cleaned.data, cleaned.count, quality.voxelSize, normals
                )
                // The signed distance field only exists while the map is alive, and it
                // meshes far more accurately than anything rebuilt from points later
                // (1.2 mm vs 15 mm on the noise benchmark), so the surface is
                // extracted now and stored with the project.
                try {
                    val sdfMesh = Mesher.buildFromSdf(rec.map, cleaned, quality.voxelSize) { }
                    if (sdfMesh != null) {
                        Store.writeMesh(projectDir, sdfMesh)
                        meta.meshStatus = "sdf"
                    }
                } catch (t: Throwable) {
                    Diag.note("SDF mesh at save failed: " + (t.message ?: t.javaClass.simpleName))
                }
                Store.writeTrajectory(projectDir, trajectory)
                Keyframes.save(projectDir, rec.keyframeImages())
                meta.photos = rec.keyframeImageCount()
                meta.pointCount = cleaned.count
                meta.areaM2 = rec.map.areaM2()
                meta.durationMs = duration
                meta.keyframes = keyframes
                meta.complete = true
                Store.saveMeta(projectDir, meta)
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
                Diag.note("Save failed: " + error)
            } finally {
                saving.set(false)
            }
            val message = error
            ui.post {
                if (message != null) {
                    busyLine.text = "Save failed: $message"
                    finishing = false
                    saveStarted = false
                    return@post
                }
                val i = Intent(this, ViewerActivity::class.java)
                i.putExtra("projectId", meta.id)
                startActivity(i)
                finish()
            }
        }, "final-save").start()
    }

    private fun format(n: Int): String {
        if (n < 1000) return n.toString()
        if (n < 1_000_000) return String.format("%.1fk", n / 1000f)
        return String.format("%.2fM", n / 1_000_000f)
    }

    private fun fail(message: String) {
        if (failed || isFinishing) return
        failed = true
        AlertDialog.Builder(this)
            .setTitle("Capture cannot start")
            .setMessage(message)
            .setCancelable(false)
            .setPositiveButton("Back") { _, _ -> finish() }
            .show()
    }
}
