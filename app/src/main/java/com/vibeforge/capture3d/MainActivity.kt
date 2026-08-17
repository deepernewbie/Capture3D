package com.vibeforge.capture3d

import android.app.Activity
import android.app.ActivityManager
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : Activity() {

    private lateinit var listColumn: LinearLayout
    private lateinit var capabilityText: TextView
    private val ui = Handler(Looper.getMainLooper())

    private var arSupported = false
    private var pendingSave: File? = null
    private var capabilitySummary = "Checking device…"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Crash.install(this)

        val scroll = ScrollView(this)
        scroll.setBackgroundColor(Ui.BG)
        val page = Ui.column(this)
        page.setPadding(Ui.dp(this, 18), Ui.dp(this, 36), Ui.dp(this, 18), Ui.dp(this, 40))

        page.addView(Ui.label(this, "ON-DEVICE SPATIAL CAPTURE"))
        page.addView(Ui.heading(this, "Capture3D"))
        page.addView(Ui.spacer(this, 14))

        val capCard = Ui.card(this)
        capCard.addView(Ui.label(this, "THIS DEVICE"))
        capabilityText = Ui.small(this, capabilitySummary)
        capCard.addView(capabilityText)
        page.addView(capCard)
        page.addView(Ui.spacer(this, 14))

        page.addView(Ui.button(this, "New capture", true) { newCaptureDialog() })
        page.addView(Ui.spacer(this, 8))
        page.addView(Ui.button(this, "Import a .capture3d file", false) { pickImport() })
        page.addView(Ui.spacer(this, 22))

        page.addView(Ui.label(this, "MY CAPTURES"))
        page.addView(Ui.spacer(this, 8))
        listColumn = Ui.column(this)
        page.addView(listColumn)

        scroll.addView(page)
        setContentView(scroll)

        showCrashIfAny()
        checkCapabilities()
    }

    override fun onResume() {
        super.onResume()
        refreshList()
    }

    private fun showCrashIfAny() {
        val text = Crash.read(this) ?: return
        Crash.clear(this)
        val body = if (text.length > 3000) text.substring(0, 3000) + "\n…" else text
        AlertDialog.Builder(this)
            .setTitle("The app closed unexpectedly last time")
            .setMessage(body)
            .setPositiveButton("Close", null)
            .show()
    }

    // --- capability check --------------------------------------------------

    private fun checkCapabilities() {
        Thread({
            val sb = StringBuilder()
            var supported = false
            try {
                var availability = ArCoreApk.getInstance().checkAvailability(this)
                var tries = 0
                // The first answer is often "still checking"; give it a few seconds.
                while (availability.isTransient && tries < 15) {
                    Thread.sleep(300)
                    availability = ArCoreApk.getInstance().checkAvailability(this)
                    tries++
                }
                supported = availability.isSupported
                sb.append("ARCore: ")
                sb.append(if (supported) "supported" else "not supported on this device")
            } catch (e: Exception) {
                sb.append("ARCore: unavailable (").append(e.javaClass.simpleName).append(")")
            }
            sb.append("\nDepth: checked when a capture starts")
            val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val memInfo = ActivityManager.MemoryInfo()
            am.getMemoryInfo(memInfo)
            sb.append("\nMemory: ").append(memInfo.totalMem / (1024 * 1024)).append(" MB total")
            sb.append("\nRecommended mode: ")
            sb.append(if (memInfo.totalMem > 6L * 1024 * 1024 * 1024) "High quality" else "Balanced")
            sb.append("\nDevice: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
            if (!supported) {
                sb.append("\n\nWithout ARCore this device cannot capture. Saved projects can still be opened and exported.")
            }
            val summary = sb.toString()
            ui.post {
                arSupported = supported
                capabilitySummary = summary
                capabilityText.text = summary
            }
        }, "capability-check").start()
    }

    // --- project list ------------------------------------------------------

    private fun refreshList() {
        listColumn.removeAllViews()
        val projects = Store.list(this)
        if (projects.isEmpty()) {
            val empty = Ui.small(this, "Nothing captured yet. Tap New capture and walk slowly around a room.")
            empty.setPadding(0, Ui.dp(this, 6), 0, 0)
            listColumn.addView(empty)
            return
        }
        val df = SimpleDateFormat("d MMM yyyy, HH:mm", Locale.getDefault())
        for (p in projects) {
            val card = Ui.card(this)
            card.orientation = LinearLayout.HORIZONTAL
            card.gravity = Gravity.CENTER_VERTICAL

            val img = ImageView(this)
            img.layoutParams = LinearLayout.LayoutParams(Ui.dp(this, 76), Ui.dp(this, 76))
            img.scaleType = ImageView.ScaleType.CENTER_CROP
            val thumb = Store.previewFile(Store.dir(this, p.id))
            if (thumb.exists()) {
                val bm = BitmapFactory.decodeFile(thumb.absolutePath)
                if (bm != null) img.setImageBitmap(bm) else img.setBackgroundColor(Ui.CARD2)
            } else {
                img.setBackgroundColor(Ui.CARD2)
            }
            card.addView(img)

            val text = Ui.column(this)
            text.setPadding(Ui.dp(this, 12), 0, 0, 0)
            val title = Ui.body(this, p.name)
            title.textSize = 17f
            text.addView(title)
            val seconds = p.durationMs / 1000
            val detail = fmt(p.pointCount) + " points · " +
                String.format("%.1f", p.areaM2) + " m² · " +
                String.format("%02d:%02d", seconds / 60, seconds % 60)
            text.addView(Ui.small(this, detail))
            text.addView(Ui.small(this, df.format(Date(p.modified)) + (if (p.complete) "" else " · incomplete")))
            card.addView(text, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

            card.setOnClickListener { openProject(p) }
            card.setOnLongClickListener {
                projectMenu(p)
                true
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
            )
            lp.setMargins(0, 0, 0, Ui.dp(this, 10))
            listColumn.addView(card, lp)
        }
    }

    private fun openProject(p: ProjectMeta) {
        if (p.pointCount == 0) {
            AlertDialog.Builder(this)
                .setTitle(p.name)
                .setMessage("This capture has no saved geometry yet.")
                .setPositiveButton("Close", null)
                .setNegativeButton("Delete") { _, _ ->
                    Store.delete(this, p.id)
                    refreshList()
                }
                .show()
            return
        }
        val i = Intent(this, ViewerActivity::class.java)
        i.putExtra("projectId", p.id)
        startActivity(i)
    }

    private fun projectMenu(p: ProjectMeta) {
        val items = arrayOf("Open", "Rename", "Duplicate", "Export package", "Delete")
        AlertDialog.Builder(this)
            .setTitle(p.name)
            .setItems(items) { _, which ->
                when (which) {
                    0 -> openProject(p)
                    1 -> renameProject(p)
                    2 -> {
                        Store.duplicate(this, p.id)
                        refreshList()
                    }
                    3 -> exportProject(p)
                    4 -> confirmDelete(p)
                }
            }
            .show()
    }

    private fun renameProject(p: ProjectMeta) {
        val input = EditText(this)
        input.setText(p.name)
        input.setTextColor(Ui.TEXT)
        AlertDialog.Builder(this)
            .setTitle("Rename capture")
            .setView(input)
            .setPositiveButton("Save") { _, _ ->
                val v = input.text.toString().trim()
                if (v.isNotEmpty()) {
                    Store.rename(this, p.id, v)
                    refreshList()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmDelete(p: ProjectMeta) {
        AlertDialog.Builder(this)
            .setTitle("Delete " + p.name + "?")
            .setMessage("The capture and everything in it will be removed from this phone.")
            .setPositiveButton("Delete") { _, _ ->
                Store.delete(this, p.id)
                refreshList()
            }
            .setNegativeButton("Keep", null)
            .show()
    }

    private fun exportProject(p: ProjectMeta) {
        Ui.toast(this, "Packaging…")
        Thread({
            var file: File? = null
            var error: String? = null
            try {
                file = Exporters.exportPackage(Store.dir(this, p.id), cacheDir, p.name)
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
            }
            val f = file
            val e = error
            ui.post {
                if (f == null) {
                    AlertDialog.Builder(this)
                        .setTitle("Export failed")
                        .setMessage(e ?: "Unknown error")
                        .setPositiveButton("Close", null)
                        .show()
                } else {
                    deliver(f)
                }
            }
        }, "export-package").start()
    }

    private fun deliver(file: File) {
        val sizeMb = file.length() / (1024f * 1024f)
        AlertDialog.Builder(this)
            .setTitle(file.name)
            .setMessage(String.format("%.1f MB ready.", sizeMb))
            .setPositiveButton("Save to device") { _, _ -> saveToDevice(file) }
            .setNegativeButton("Share") { _, _ ->
                try {
                    val uri = androidx.core.content.FileProvider.getUriForFile(
                        this, "com.vibeforge.capture3d.files", file
                    )
                    val send = Intent(Intent.ACTION_SEND)
                    send.type = "application/octet-stream"
                    send.putExtra(Intent.EXTRA_STREAM, uri)
                    send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    startActivity(Intent.createChooser(send, "Share " + file.name))
                } catch (ex: Exception) {
                    Ui.toast(this, "Saved at " + file.absolutePath)
                }
            }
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

    private fun copyToUri(source: File, uri: android.net.Uri) {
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

    // --- new capture -------------------------------------------------------

    private fun newCaptureDialog() {
        if (!arSupported) {
            AlertDialog.Builder(this)
                .setTitle("Capture unavailable")
                .setMessage(capabilitySummary + "\n\nCapture needs ARCore. If ARCore is still installing, wait a moment and try again.")
                .setPositiveButton("Close", null)
                .show()
            return
        }

        val box = Ui.column(this)
        box.setPadding(Ui.dp(this, 22), Ui.dp(this, 12), Ui.dp(this, 22), 0)

        val name = EditText(this)
        name.hint = "Capture name"
        name.inputType = InputType.TYPE_CLASS_TEXT
        name.setText("Capture " + (Store.list(this).size + 1))
        name.setTextColor(Ui.TEXT)
        box.addView(name)

        box.addView(Ui.spacer(this, 10))
        box.addView(Ui.label(this, "QUALITY"))
        val group = RadioGroup(this)
        for (q in Quality.values()) {
            val rb = RadioButton(this)
            rb.text = q.label + "  ·  " + describe(q)
            rb.id = q.ordinal + 1000
            rb.setTextColor(Ui.TEXT)
            group.addView(rb)
        }
        group.check(Quality.BALANCED.ordinal + 1000)
        box.addView(group)

        val saver = android.widget.CheckBox(this)
        saver.text = "Battery saver capture"
        saver.setTextColor(Ui.TEXT)
        box.addView(saver)

        box.addView(Ui.spacer(this, 10))
        box.addView(Ui.label(this, "DEPTH SOURCE"))
        val depthGroup = RadioGroup(this)
        val rawBtn = RadioButton(this)
        rawBtn.text = "Raw depth  ·  sharper, sparser"
        rawBtn.id = 2001
        rawBtn.setTextColor(Ui.TEXT)
        val smoothBtn = RadioButton(this)
        smoothBtn.text = "Smooth depth  ·  denser, try if raw gives nothing"
        smoothBtn.id = 2002
        smoothBtn.setTextColor(Ui.TEXT)
        depthGroup.addView(rawBtn)
        depthGroup.addView(smoothBtn)
        depthGroup.check(2001)
        box.addView(depthGroup)

        AlertDialog.Builder(this)
            .setTitle("New capture")
            .setView(box)
            .setPositiveButton("Start") { _, _ ->
                val chosen = Quality.values().firstOrNull { it.ordinal + 1000 == group.checkedRadioButtonId }
                    ?: Quality.BALANCED
                val title = name.text.toString().trim().ifEmpty { "Capture" }
                val meta = Store.create(this, title, chosen)
                val i = Intent(this, CaptureActivity::class.java)
                i.putExtra("projectId", meta.id)
                i.putExtra("batterySaver", saver.isChecked)
                i.putExtra("depthSource", if (depthGroup.checkedRadioButtonId == 2002) "smooth" else "raw")
                startActivity(i)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun describe(q: Quality): String = when (q) {
        Quality.FAST -> "3.5 cm detail, lightest"
        Quality.BALANCED -> "2.5 cm detail, recommended"
        Quality.HIGH -> "1.8 cm detail, needs a strong phone"
        Quality.ULTRA -> "1.4 cm detail, one room or object"
    }

    // --- import ------------------------------------------------------------

    private fun pickImport() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT)
        i.addCategory(Intent.CATEGORY_OPENABLE)
        i.type = "*/*"
        try {
            startActivityForResult(i, 200)
        } catch (e: Exception) {
            Ui.toast(this, "No file picker available on this device")
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 300) {
            val source = pendingSave
            pendingSave = null
            val target = data?.data
            if (resultCode == RESULT_OK && source != null && target != null) copyToUri(source, target)
            return
        }
        if (requestCode != 200 || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        Ui.toast(this, "Importing…")
        Thread({
            var error: String? = null
            var name: String? = null
            try {
                val stream = contentResolver.openInputStream(uri)
                if (stream == null) {
                    error = "The file could not be opened"
                } else {
                    stream.use {
                        val meta = Store.importZip(this, it)
                        name = meta.name
                    }
                }
            } catch (t: Throwable) {
                error = t.message ?: t.javaClass.simpleName
            }
            val e = error
            val n = name
            ui.post {
                refreshList()
                if (e != null) {
                    AlertDialog.Builder(this)
                        .setTitle("Import failed")
                        .setMessage(e)
                        .setPositiveButton("Close", null)
                        .show()
                } else {
                    Ui.toast(this, "Imported " + (n ?: "capture"))
                }
            }
        }, "import").start()
    }

    private fun fmt(n: Int): String {
        if (n < 1000) return n.toString()
        if (n < 1_000_000) return String.format("%.1fk", n / 1000f)
        return String.format("%.2fM", n / 1_000_000f)
    }
}
