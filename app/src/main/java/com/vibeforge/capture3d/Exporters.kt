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

    // --- mesh exports ------------------------------------------------------

    /** OBJ with vertex colours and normals; the most widely readable mesh format. */
    fun writeMeshObj(target: File, mesh: Mesh) {
        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            stream.write("# Capture3D surface mesh\n".toByteArray())
            val sb = StringBuilder(1 shl 16)
            for (v in 0 until mesh.vertexCount) {
                sb.append("v ").append(mesh.positions[v * 3]).append(' ')
                    .append(mesh.positions[v * 3 + 1]).append(' ')
                    .append(mesh.positions[v * 3 + 2]).append(' ')
                    .append(round3(mesh.colors[v * 3])).append(' ')
                    .append(round3(mesh.colors[v * 3 + 1])).append(' ')
                    .append(round3(mesh.colors[v * 3 + 2])).append('\n')
                if (sb.length > 60000) {
                    stream.write(sb.toString().toByteArray()); sb.setLength(0)
                }
            }
            for (v in 0 until mesh.vertexCount) {
                sb.append("vn ").append(round3(mesh.normals[v * 3])).append(' ')
                    .append(round3(mesh.normals[v * 3 + 1])).append(' ')
                    .append(round3(mesh.normals[v * 3 + 2])).append('\n')
                if (sb.length > 60000) {
                    stream.write(sb.toString().toByteArray()); sb.setLength(0)
                }
            }
            for (t in 0 until mesh.triangleCount) {
                val a = mesh.indices[t * 3] + 1
                val b = mesh.indices[t * 3 + 1] + 1
                val c = mesh.indices[t * 3 + 2] + 1
                sb.append("f ").append(a).append("//").append(a).append(' ')
                    .append(b).append("//").append(b).append(' ')
                    .append(c).append("//").append(c).append('\n')
                if (sb.length > 60000) {
                    stream.write(sb.toString().toByteArray()); sb.setLength(0)
                }
            }
            if (sb.isNotEmpty()) stream.write(sb.toString().toByteArray())
        }
    }

    /** Binary PLY with normals, colours and a face list. */
    fun writeMeshPly(target: File, mesh: Mesh) {
        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            val header = StringBuilder()
            header.append("ply\nformat binary_little_endian 1.0\n")
            header.append("comment Created by Capture3D on device\n")
            header.append("element vertex ").append(mesh.vertexCount).append('\n')
            header.append("property float x\nproperty float y\nproperty float z\n")
            header.append("property float nx\nproperty float ny\nproperty float nz\n")
            header.append("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            header.append("element face ").append(mesh.triangleCount).append('\n')
            header.append("property list uchar int vertex_indices\n")
            header.append("end_header\n")
            stream.write(header.toString().toByteArray(Charsets.US_ASCII))

            val chunk = 2048
            val vb = ByteBuffer.allocate(chunk * 27).order(ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < mesh.vertexCount) {
                vb.clear()
                val end = minOf(mesh.vertexCount, i + chunk)
                var j = i
                while (j < end) {
                    vb.putFloat(mesh.positions[j * 3]); vb.putFloat(mesh.positions[j * 3 + 1]); vb.putFloat(mesh.positions[j * 3 + 2])
                    vb.putFloat(mesh.normals[j * 3]); vb.putFloat(mesh.normals[j * 3 + 1]); vb.putFloat(mesh.normals[j * 3 + 2])
                    vb.put(toByte(mesh.colors[j * 3])); vb.put(toByte(mesh.colors[j * 3 + 1])); vb.put(toByte(mesh.colors[j * 3 + 2]))
                    j++
                }
                stream.write(vb.array(), 0, (end - i) * 27)
                i = end
            }
            val fb = ByteBuffer.allocate(chunk * 13).order(ByteOrder.LITTLE_ENDIAN)
            i = 0
            while (i < mesh.triangleCount) {
                fb.clear()
                val end = minOf(mesh.triangleCount, i + chunk)
                var j = i
                while (j < end) {
                    fb.put(3)
                    fb.putInt(mesh.indices[j * 3]); fb.putInt(mesh.indices[j * 3 + 1]); fb.putInt(mesh.indices[j * 3 + 2])
                    j++
                }
                stream.write(fb.array(), 0, (end - i) * 13)
                i = end
            }
        }
    }

    /** Binary glTF triangle mesh, for viewers and 3D printing pipelines. */
    fun writeMeshGlb(target: File, mesh: Mesh) {
        val vCount = mesh.vertexCount
        val iCount = mesh.triangleCount * 3
        val posBytes = vCount * 12
        val nrmBytes = vCount * 12
        val colBytes = vCount * 4
        val idxBytes = iCount * 4
        val binLength = posBytes + nrmBytes + colBytes + idxBytes

        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE; var minZ = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE
        for (v in 0 until vCount) {
            val x = mesh.positions[v * 3]; val y = mesh.positions[v * 3 + 1]; val z = mesh.positions[v * 3 + 2]
            if (x < minX) minX = x
            if (y < minY) minY = y
            if (z < minZ) minZ = z
            if (x > maxX) maxX = x
            if (y > maxY) maxY = y
            if (z > maxZ) maxZ = z
        }

        val json = StringBuilder()
        json.append("{\"asset\":{\"version\":\"2.0\",\"generator\":\"Capture3D\"},")
        json.append("\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],")
        json.append("\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},\"indices\":3,\"mode\":4}]}],")
        json.append("\"buffers\":[{\"byteLength\":").append(binLength).append("}],")
        json.append("\"bufferViews\":[")
        json.append("{\"buffer\":0,\"byteOffset\":0,\"byteLength\":").append(posBytes).append(",\"target\":34962},")
        json.append("{\"buffer\":0,\"byteOffset\":").append(posBytes).append(",\"byteLength\":").append(nrmBytes).append(",\"target\":34962},")
        json.append("{\"buffer\":0,\"byteOffset\":").append(posBytes + nrmBytes).append(",\"byteLength\":").append(colBytes).append(",\"target\":34962},")
        json.append("{\"buffer\":0,\"byteOffset\":").append(posBytes + nrmBytes + colBytes).append(",\"byteLength\":").append(idxBytes).append(",\"target\":34963}],")
        json.append("\"accessors\":[")
        json.append("{\"bufferView\":0,\"componentType\":5126,\"count\":").append(vCount)
        json.append(",\"type\":\"VEC3\",\"min\":[").append(minX).append(",").append(minY).append(",").append(minZ)
        json.append("],\"max\":[").append(maxX).append(",").append(maxY).append(",").append(maxZ).append("]},")
        json.append("{\"bufferView\":1,\"componentType\":5126,\"count\":").append(vCount).append(",\"type\":\"VEC3\"},")
        json.append("{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":").append(vCount).append(",\"type\":\"VEC4\"},")
        json.append("{\"bufferView\":3,\"componentType\":5125,\"count\":").append(iCount).append(",\"type\":\"SCALAR\"}]}")

        var jsonBytes = json.toString().toByteArray(Charsets.UTF_8)
        val jsonPad = (4 - (jsonBytes.size % 4)) % 4
        if (jsonPad > 0) {
            val padded = ByteArray(jsonBytes.size + jsonPad)
            System.arraycopy(jsonBytes, 0, padded, 0, jsonBytes.size)
            for (k in jsonBytes.size until padded.size) padded[k] = 0x20
            jsonBytes = padded
        }
        val totalLength = 12 + 8 + jsonBytes.size + 8 + binLength

        val out = BufferedOutputStream(FileOutputStream(target), 1 shl 16)
        out.use { stream ->
            writeLE(stream, 0x46546C67)
            writeLE(stream, 2)
            writeLE(stream, totalLength)
            writeLE(stream, jsonBytes.size)
            writeLE(stream, 0x4E4F534A)
            stream.write(jsonBytes)
            writeLE(stream, binLength)
            writeLE(stream, 0x004E4942)

            val chunk = 2048
            val buf = ByteBuffer.allocate(chunk * 12).order(ByteOrder.LITTLE_ENDIAN)
            var k = 0
            while (k < vCount) {
                buf.clear()
                val end = minOf(vCount, k + chunk)
                var j = k
                while (j < end) {
                    buf.putFloat(mesh.positions[j * 3]); buf.putFloat(mesh.positions[j * 3 + 1]); buf.putFloat(mesh.positions[j * 3 + 2])
                    j++
                }
                stream.write(buf.array(), 0, (end - k) * 12)
                k = end
            }
            k = 0
            while (k < vCount) {
                buf.clear()
                val end = minOf(vCount, k + chunk)
                var j = k
                while (j < end) {
                    buf.putFloat(mesh.normals[j * 3]); buf.putFloat(mesh.normals[j * 3 + 1]); buf.putFloat(mesh.normals[j * 3 + 2])
                    j++
                }
                stream.write(buf.array(), 0, (end - k) * 12)
                k = end
            }
            val cbuf = ByteBuffer.allocate(chunk * 4).order(ByteOrder.LITTLE_ENDIAN)
            k = 0
            while (k < vCount) {
                cbuf.clear()
                val end = minOf(vCount, k + chunk)
                var j = k
                while (j < end) {
                    cbuf.put(toByte(mesh.colors[j * 3])); cbuf.put(toByte(mesh.colors[j * 3 + 1]))
                    cbuf.put(toByte(mesh.colors[j * 3 + 2])); cbuf.put(0xFF.toByte())
                    j++
                }
                stream.write(cbuf.array(), 0, (end - k) * 4)
                k = end
            }
            val ibuf = ByteBuffer.allocate(chunk * 4).order(ByteOrder.LITTLE_ENDIAN)
            k = 0
            while (k < iCount) {
                ibuf.clear()
                val end = minOf(iCount, k + chunk)
                var j = k
                while (j < end) {
                    ibuf.putInt(mesh.indices[j])
                    j++
                }
                stream.write(ibuf.array(), 0, (end - k) * 4)
                k = end
            }
        }
    }

    fun exportMesh(mesh: Mesh, cacheDir: File, name: String, format: String): File {
        val target = File(exportDir(cacheDir), safeName(name) + "_mesh." + format)
        when (format) {
            "obj" -> writeMeshObj(target, mesh)
            "ply" -> writeMeshPly(target, mesh)
            else -> writeMeshGlb(target, mesh)
        }
        return target
    }

    /** Standard 3D Gaussian splatting ply, readable by desktop splat viewers and trainers. */
    fun exportSplats(cloud: GaussianCloud, cacheDir: File, name: String): File {
        val target = File(exportDir(cacheDir), safeName(name) + "_splat.ply")
        Gaussians.writePly(target, cloud)
        return target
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
