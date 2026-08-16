package com.vibeforge.capture3d

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * On-device exporters. Everything is written straight to a file in the app's
 * cache/exports folder, which the share sheet then hands to another app.
 */
object Exporters {

    fun exportDir(cacheDir: File): File {
        val d = File(cacheDir, "exports")
        if (!d.exists()) d.mkdirs()
        return d
    }

    private fun safeName(name: String): String {
        val cleaned = name.replace(Regex("[^A-Za-z0-9 _-]"), "").trim().replace(' ', '_')
        return if (cleaned.isEmpty()) "capture" else cleaned
    }

    /** Binary little-endian PLY with vertex colours. */
    fun writePly(target: File, points: PointData, stride: Int): Int {
        val count = countWithStride(points.count, stride)
        var written = 0
        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            val header = StringBuilder()
            header.append("ply\n")
            header.append("format binary_little_endian 1.0\n")
            header.append("comment Created by Capture3D on device\n")
            header.append("element vertex ").append(count).append("\n")
            header.append("property float x\n")
            header.append("property float y\n")
            header.append("property float z\n")
            header.append("property uchar red\n")
            header.append("property uchar green\n")
            header.append("property uchar blue\n")
            header.append("end_header\n")
            stream.write(header.toString().toByteArray(Charsets.US_ASCII))

            val chunk = 4096
            val buf = ByteBuffer.allocate(chunk * 15).order(ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < points.count) {
                buf.clear()
                var n = 0
                while (i < points.count && n < chunk) {
                    val o = i * 6
                    buf.putFloat(points.data[o])
                    buf.putFloat(points.data[o + 1])
                    buf.putFloat(points.data[o + 2])
                    buf.put(toByte(points.data[o + 3]))
                    buf.put(toByte(points.data[o + 4]))
                    buf.put(toByte(points.data[o + 5]))
                    n++
                    written++
                    i += stride
                }
                stream.write(buf.array(), 0, n * 15)
            }
        }
        return written
    }

    /** OBJ with per-vertex colours after the position, which most viewers accept. */
    fun writeObj(target: File, points: PointData, stride: Int): Int {
        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        var written = 0
        out.use { stream ->
            stream.write("# Capture3D point cloud export\n".toByteArray())
            stream.write("# v x y z r g b\n".toByteArray())
            val sb = StringBuilder(1 shl 16)
            var i = 0
            while (i < points.count) {
                val o = i * 6
                sb.append("v ")
                sb.append(points.data[o]).append(' ')
                sb.append(points.data[o + 1]).append(' ')
                sb.append(points.data[o + 2]).append(' ')
                sb.append(round3(points.data[o + 3])).append(' ')
                sb.append(round3(points.data[o + 4])).append(' ')
                sb.append(round3(points.data[o + 5])).append('\n')
                written++
                if (sb.length > 60000) {
                    stream.write(sb.toString().toByteArray())
                    sb.setLength(0)
                }
                i += stride
            }
            if (sb.isNotEmpty()) stream.write(sb.toString().toByteArray())
        }
        return written
    }

    /** Binary glTF holding a POINTS primitive with POSITION and COLOR_0. */
    fun writeGlb(target: File, points: PointData, stride: Int): Int {
        val count = countWithStride(points.count, stride)
        if (count == 0) return 0

        val posBytes = count * 12
        val colBytes = count * 4
        val binLength = posBytes + colBytes

        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE; var minZ = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE
        var i = 0
        while (i < points.count) {
            val o = i * 6
            val x = points.data[o]; val y = points.data[o + 1]; val z = points.data[o + 2]
            if (x < minX) minX = x
            if (y < minY) minY = y
            if (z < minZ) minZ = z
            if (x > maxX) maxX = x
            if (y > maxY) maxY = y
            if (z > maxZ) maxZ = z
            i += stride
        }

        val json = StringBuilder()
        json.append("{\"asset\":{\"version\":\"2.0\",\"generator\":\"Capture3D\"},")
        json.append("\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],")
        json.append("\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"COLOR_0\":1},\"mode\":0}]}],")
        json.append("\"buffers\":[{\"byteLength\":").append(binLength).append("}],")
        json.append("\"bufferViews\":[")
        json.append("{\"buffer\":0,\"byteOffset\":0,\"byteLength\":").append(posBytes).append(",\"target\":34962},")
        json.append("{\"buffer\":0,\"byteOffset\":").append(posBytes).append(",\"byteLength\":").append(colBytes).append(",\"target\":34962}],")
        json.append("\"accessors\":[")
        json.append("{\"bufferView\":0,\"componentType\":5126,\"count\":").append(count)
        json.append(",\"type\":\"VEC3\",\"min\":[").append(minX).append(",").append(minY).append(",").append(minZ)
        json.append("],\"max\":[").append(maxX).append(",").append(maxY).append(",").append(maxZ).append("]},")
        json.append("{\"bufferView\":1,\"componentType\":5121,\"normalized\":true,\"count\":").append(count)
        json.append(",\"type\":\"VEC4\"}]}")

        var jsonBytes = json.toString().toByteArray(Charsets.UTF_8)
        val jsonPad = (4 - (jsonBytes.size % 4)) % 4
        if (jsonPad > 0) {
            val padded = ByteArray(jsonBytes.size + jsonPad)
            System.arraycopy(jsonBytes, 0, padded, 0, jsonBytes.size)
            for (k in jsonBytes.size until padded.size) padded[k] = 0x20
            jsonBytes = padded
        }
        val binPad = (4 - (binLength % 4)) % 4
        val totalLength = 12 + 8 + jsonBytes.size + 8 + binLength + binPad

        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            writeLE(stream, 0x46546C67)          // "glTF"
            writeLE(stream, 2)
            writeLE(stream, totalLength)

            writeLE(stream, jsonBytes.size)
            writeLE(stream, 0x4E4F534A)          // "JSON"
            stream.write(jsonBytes)

            writeLE(stream, binLength + binPad)
            writeLE(stream, 0x004E4942)          // "BIN"

            val chunk = 4096
            val posBuf = ByteBuffer.allocate(chunk * 12).order(ByteOrder.LITTLE_ENDIAN)
            var k = 0
            while (k < points.count) {
                posBuf.clear()
                var n = 0
                while (k < points.count && n < chunk) {
                    val o = k * 6
                    posBuf.putFloat(points.data[o])
                    posBuf.putFloat(points.data[o + 1])
                    posBuf.putFloat(points.data[o + 2])
                    n++
                    k += stride
                }
                stream.write(posBuf.array(), 0, n * 12)
            }
            val colBuf = ByteBuffer.allocate(chunk * 4).order(ByteOrder.LITTLE_ENDIAN)
            k = 0
            while (k < points.count) {
                colBuf.clear()
                var n = 0
                while (k < points.count && n < chunk) {
                    val o = k * 6
                    colBuf.put(toByte(points.data[o + 3]))
                    colBuf.put(toByte(points.data[o + 4]))
                    colBuf.put(toByte(points.data[o + 5]))
                    colBuf.put(0xFF.toByte())
                    n++
                    k += stride
                }
                stream.write(colBuf.array(), 0, n * 4)
            }
            for (p in 0 until binPad) stream.write(0)
        }
        return count
    }

    fun exportPackage(projectDir: File, cacheDir: File, name: String): File {
        val target = File(exportDir(cacheDir), safeName(name) + ".capture3d")
        Store.zipProject(projectDir, target)
        return target
    }

    fun exportPly(points: PointData, cacheDir: File, name: String, stride: Int): File {
        val target = File(exportDir(cacheDir), safeName(name) + ".ply")
        writePly(target, points, stride)
        return target
    }

    fun exportObj(points: PointData, cacheDir: File, name: String, stride: Int): File {
        val target = File(exportDir(cacheDir), safeName(name) + ".obj")
        writeObj(target, points, stride)
        return target
    }

    fun exportGlb(points: PointData, cacheDir: File, name: String, stride: Int): File {
        val target = File(exportDir(cacheDir), safeName(name) + ".glb")
        writeGlb(target, points, stride)
        return target
    }

    private fun countWithStride(total: Int, stride: Int): Int =
        if (stride <= 1) total else (total + stride - 1) / stride

    private fun toByte(v: Float): Byte = (v.coerceIn(0f, 1f) * 255f).toInt().toByte()

    private fun round3(v: Float): String {
        val r = Math.round(v * 1000f) / 1000f
        return r.toString()
    }

    private fun writeLE(stream: OutputStream, value: Int) {
        stream.write(value and 0xFF)
        stream.write((value ushr 8) and 0xFF)
        stream.write((value ushr 16) and 0xFF)
        stream.write((value ushr 24) and 0xFF)
    }
}
