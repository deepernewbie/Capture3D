package com.vibeforge.capture3d

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * A small colour image kept from the capture, with everything needed to reproject
 * the scene into it: the world-to-camera matrix and the pinhole intrinsics that
 * match this image's pixel grid.
 *
 * These are the training views. Without them no photometric optimisation is possible,
 * which is why they are collected during capture rather than derived later.
 */
class KeyframeImage(
    val width: Int,
    val height: Int,
    val rgb: ByteArray,          // 3 bytes per pixel, row major
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val view: FloatArray         // world (project local frame) to camera, column major
) {
    fun toJson(index: Int): JSONObject {
        val o = JSONObject()
        o.put("file", fileName(index))
        o.put("width", width)
        o.put("height", height)
        o.put("fx", fx.toDouble()); o.put("fy", fy.toDouble())
        o.put("cx", cx.toDouble()); o.put("cy", cy.toDouble())
        val m = JSONArray()
        for (v in view) m.put(v.toDouble())
        o.put("view", m)
        return o
    }

    companion object {
        fun fileName(index: Int): String = String.format("kf_%04d.jpg", index)

        /**
         * Builds the world-to-camera matrix from a camera-to-world matrix, offsetting
         * into the project's local frame. A rigid transform inverts by transposing the
         * rotation and rotating the negated translation, so no general inverse is needed.
         */
        fun viewFromCameraMatrix(
            cam: FloatArray, originX: Float, originY: Float, originZ: Float
        ): FloatArray {
            val tx = cam[12] - originX
            val ty = cam[13] - originY
            val tz = cam[14] - originZ
            val out = FloatArray(16)
            // Transpose of the rotation part.
            out[0] = cam[0]; out[4] = cam[1]; out[8] = cam[2]
            out[1] = cam[4]; out[5] = cam[5]; out[9] = cam[6]
            out[2] = cam[8]; out[6] = cam[9]; out[10] = cam[10]
            out[3] = 0f; out[7] = 0f; out[11] = 0f
            out[12] = -(cam[0] * tx + cam[1] * ty + cam[2] * tz)
            out[13] = -(cam[4] * tx + cam[5] * ty + cam[6] * tz)
            out[14] = -(cam[8] * tx + cam[9] * ty + cam[10] * tz)
            out[15] = 1f
            return out
        }
    }
}

object Keyframes {

    fun dir(projectDir: File): File = File(projectDir, "cameras/frames")

    fun save(projectDir: File, frames: List<KeyframeImage>) {
        if (frames.isEmpty()) return
        val folder = dir(projectDir)
        folder.mkdirs()
        val arr = JSONArray()
        for (i in frames.indices) {
            val f = frames[i]
            writeJpeg(File(folder, KeyframeImage.fileName(i)), f)
            arr.put(f.toJson(i))
        }
        val root = JSONObject()
        root.put("version", Store.FORMAT_VERSION)
        root.put("frames", arr)
        Store.writeAtomic(File(projectDir, "cameras/keyframes.json"), root.toString(1).toByteArray())
    }

    private fun writeJpeg(target: File, frame: KeyframeImage) {
        val pixels = IntArray(frame.width * frame.height)
        var i = 0
        while (i < pixels.size) {
            val o = i * 3
            val r = frame.rgb[o].toInt() and 0xFF
            val g = frame.rgb[o + 1].toInt() and 0xFF
            val b = frame.rgb[o + 2].toInt() and 0xFF
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            i++
        }
        val bitmap = android.graphics.Bitmap.createBitmap(
            pixels, frame.width, frame.height, android.graphics.Bitmap.Config.ARGB_8888
        )
        Store.saveJpeg(target, bitmap, 88)
        bitmap.recycle()
    }

    fun load(projectDir: File, limit: Int): List<KeyframeImage> {
        val index = File(projectDir, "cameras/keyframes.json")
        if (!index.exists()) return emptyList()
        val out = ArrayList<KeyframeImage>()
        try {
            val arr = JSONObject(index.readText()).optJSONArray("frames") ?: return out
            // Spread the chosen views across the whole capture rather than taking a run
            // of near identical frames from the start.
            val stride = if (arr.length() > limit && limit > 0) arr.length() / limit else 1
            var i = 0
            while (i < arr.length() && out.size < limit) {
                val o = arr.getJSONObject(i)
                val file = File(dir(projectDir), o.optString("file"))
                if (file.exists()) {
                    val loaded = readJpeg(file, o)
                    if (loaded != null) out.add(loaded)
                }
                i += stride
            }
        } catch (e: Exception) {
            Diag.note("Could not read keyframes: " + (e.message ?: ""))
        }
        return out
    }

    private fun readJpeg(file: File, meta: JSONObject): KeyframeImage? {
        val bitmap = android.graphics.BitmapFactory.decodeFile(file.absolutePath) ?: return null
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        bitmap.recycle()
        val rgb = ByteArray(w * h * 3)
        var i = 0
        while (i < pixels.size) {
            val p = pixels[i]
            rgb[i * 3] = ((p shr 16) and 0xFF).toByte()
            rgb[i * 3 + 1] = ((p shr 8) and 0xFF).toByte()
            rgb[i * 3 + 2] = (p and 0xFF).toByte()
            i++
        }
        val viewArr = meta.optJSONArray("view") ?: return null
        val view = FloatArray(16)
        for (k in 0 until 16) view[k] = viewArr.optDouble(k, 0.0).toFloat()
        // Intrinsics were recorded for the stored size; rescale if the jpeg differs.
        val storedW = meta.optInt("width", w)
        val storedH = meta.optInt("height", h)
        val sx = w.toFloat() / storedW.toFloat()
        val sy = h.toFloat() / storedH.toFloat()
        return KeyframeImage(
            w, h, rgb,
            meta.optDouble("fx", 100.0).toFloat() * sx,
            meta.optDouble("fy", 100.0).toFloat() * sy,
            meta.optDouble("cx", w / 2.0).toFloat() * sx,
            meta.optDouble("cy", h / 2.0).toFloat() * sy,
            view
        )
    }
}
