package com.vibeforge.capture3d

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

class ProjectMeta {
    var id: String = ""
    var name: String = "Untitled"
    var created: Long = 0
    var modified: Long = 0
    var durationMs: Long = 0
    var pointCount: Int = 0
    var voxelSize: Float = 0.025f
    var areaM2: Float = 0f
    var keyframes: Int = 0
    var depthMode: String = "unknown"
    var quality: String = Quality.BALANCED.name
    var device: String = ""
    var complete: Boolean = false
    var photos: Int = 0
    var meshStatus: String = "none"
    var gaussianStatus: String = "none"
    var formatVersion: Int = Store.FORMAT_VERSION

    fun toJson(): JSONObject {
        val o = JSONObject()
        o.put("format", "capture3d")
        o.put("formatVersion", formatVersion)
        o.put("id", id)
        o.put("name", name)
        o.put("created", created)
        o.put("modified", modified)
        o.put("durationMs", durationMs)
        o.put("pointCount", pointCount)
        o.put("voxelSize", voxelSize.toDouble())
        o.put("areaM2", areaM2.toDouble())
        o.put("keyframes", keyframes)
        o.put("depthMode", depthMode)
        o.put("quality", quality)
        o.put("device", device)
        o.put("complete", complete)
        o.put("photos", photos)
        o.put("meshStatus", meshStatus)
        o.put("gaussianStatus", gaussianStatus)
        return o
    }

    companion object {
        fun fromJson(o: JSONObject): ProjectMeta {
            val m = ProjectMeta()
            m.formatVersion = o.optInt("formatVersion", 1)
            m.id = o.optString("id", "")
            m.name = o.optString("name", "Untitled")
            m.created = o.optLong("created", 0)
            m.modified = o.optLong("modified", 0)
            m.durationMs = o.optLong("durationMs", 0)
            m.pointCount = o.optInt("pointCount", 0)
            m.voxelSize = o.optDouble("voxelSize", 0.025).toFloat()
            m.areaM2 = o.optDouble("areaM2", 0.0).toFloat()
            m.keyframes = o.optInt("keyframes", 0)
            m.depthMode = o.optString("depthMode", "unknown")
            m.quality = o.optString("quality", Quality.BALANCED.name)
            m.device = o.optString("device", "")
            m.complete = o.optBoolean("complete", false)
            m.photos = o.optInt("photos", 0)
            m.meshStatus = o.optString("meshStatus", "none")
            m.gaussianStatus = o.optString("gaussianStatus", "none")
            return m
        }
    }
}

/** Interleaved x, y, z, r, g, b floats plus the bounds of the cloud. */
class PointData(val data: FloatArray, val count: Int) {
    /** Optional oriented unit normals, 3 per point. */
    var normals: FloatArray? = null
    var minX = 0f; var minY = 0f; var minZ = 0f
    var maxX = 0f; var maxY = 0f; var maxZ = 0f

    // A handful of stray points should not decide where the floor sits or how far the
    // camera pulls back, so framing uses percentiles rather than the raw extremes.
    var lowX = 0f; var lowY = 0f; var lowZ = 0f
    var highX = 0f; var highY = 0f; var highZ = 0f

    fun computeBounds() {
        if (count == 0) return
        minX = Float.MAX_VALUE; minY = Float.MAX_VALUE; minZ = Float.MAX_VALUE
        maxX = -Float.MAX_VALUE; maxY = -Float.MAX_VALUE; maxZ = -Float.MAX_VALUE
        var i = 0
        while (i < count * 6) {
            val x = data[i]; val y = data[i + 1]; val z = data[i + 2]
            if (x < minX) minX = x
            if (y < minY) minY = y
            if (z < minZ) minZ = z
            if (x > maxX) maxX = x
            if (y > maxY) maxY = y
            if (z > maxZ) maxZ = z
            i += 6
        }
        computePercentiles()
    }

    private fun computePercentiles() {
        val sampleTarget = 20000
        val stride = if (count > sampleTarget) count / sampleTarget else 1
        val n = (count + stride - 1) / stride
        if (n < 20) {
            lowX = minX; lowY = minY; lowZ = minZ
            highX = maxX; highY = maxY; highZ = maxZ
            return
        }
        val xs = FloatArray(n)
        val ys = FloatArray(n)
        val zs = FloatArray(n)
        var w = 0
        var i = 0
        while (i < count && w < n) {
            val o = i * 6
            xs[w] = data[o]; ys[w] = data[o + 1]; zs[w] = data[o + 2]
            w++
            i += stride
        }
        java.util.Arrays.sort(xs, 0, w)
        java.util.Arrays.sort(ys, 0, w)
        java.util.Arrays.sort(zs, 0, w)
        val lo = (w * 2) / 100
        val hi = (w * 98) / 100 - 1
        lowX = xs[lo]; lowY = ys[lo]; lowZ = zs[lo]
        highX = xs[hi.coerceAtLeast(lo)]
        highY = ys[hi.coerceAtLeast(lo)]
        highZ = zs[hi.coerceAtLeast(lo)]
    }

    fun centerX(): Float = (lowX + highX) * 0.5f
    fun centerY(): Float = (lowY + highY) * 0.5f
    fun centerZ(): Float = (lowZ + highZ) * 0.5f

    /** Height of the lowest reliable geometry, used to place the floor grid. */
    fun floorY(): Float = lowY

    fun radius(): Float {
        val dx = highX - lowX; val dy = highY - lowY; val dz = highZ - lowZ
        val r = Math.sqrt((dx * dx + dy * dy + dz * dz).toDouble()).toFloat() * 0.5f
        return if (r < 0.5f) 1.5f else r
    }
}

/** A recorded camera position along the physical capture path. */
class TrajectorySample(
    val x: Float, val y: Float, val z: Float,
    val qx: Float, val qy: Float, val qz: Float, val qw: Float,
    val t: Float
)

object Store {
    const val FORMAT_VERSION = 1
    private const val POINT_MAGIC = 0x50443343      // "C3DP" little endian
    private const val TRAJ_MAGIC = 0x54443343       // "C3DT" little endian
    private const val MESH_MAGIC = 0x4D443343       // "C3DM" little endian
    private const val SPLAT_MAGIC = 0x47443343      // "C3DG" little endian

    fun root(ctx: Context): File {
        val f = File(ctx.filesDir, "projects")
        if (!f.exists()) f.mkdirs()
        return f
    }

    fun dir(ctx: Context, id: String): File = File(root(ctx), id)

    fun list(ctx: Context): List<ProjectMeta> {
        val out = ArrayList<ProjectMeta>()
        val dirs = root(ctx).listFiles() ?: return out
        for (d in dirs) {
            if (!d.isDirectory) continue
            val m = loadMeta(d) ?: continue
            out.add(m)
        }
        out.sortByDescending { it.modified }
        return out
    }

    fun create(ctx: Context, name: String, quality: Quality): ProjectMeta {
        val id = "cap_" + System.currentTimeMillis()
        val d = dir(ctx, id)
        d.mkdirs()
        File(d, "reconstruction").mkdirs()
        File(d, "cameras").mkdirs()
        File(d, "cameras/frames").mkdirs()
        File(d, "thumbnails").mkdirs()
        File(d, "metadata").mkdirs()
        val m = ProjectMeta()
        m.id = id
        m.name = name
        m.created = System.currentTimeMillis()
        m.modified = m.created
        m.quality = quality.name
        m.voxelSize = quality.voxelSize
        m.device = android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL
        saveMeta(d, m)
        return m
    }

    fun saveMeta(projectDir: File, meta: ProjectMeta) {
        meta.modified = System.currentTimeMillis()
        writeAtomic(File(projectDir, "project.json"), meta.toJson().toString(2).toByteArray())
    }

    fun loadMeta(projectDir: File): ProjectMeta? {
        val f = File(projectDir, "project.json")
        if (!f.exists()) return null
        return try {
            val m = ProjectMeta.fromJson(JSONObject(f.readText()))
            if (m.id.isEmpty()) m.id = projectDir.name
            m
        } catch (e: Exception) {
            Diag.note("Could not read " + projectDir.name + ": " + (e.message ?: ""))
            null
        }
    }

    fun delete(ctx: Context, id: String): Boolean = dir(ctx, id).deleteRecursively()

    fun duplicate(ctx: Context, id: String): ProjectMeta? {
        val src = dir(ctx, id)
        val meta = loadMeta(src) ?: return null
        val newId = "cap_" + System.currentTimeMillis()
        val dst = dir(ctx, newId)
        return try {
            src.copyRecursively(dst, true)
            meta.id = newId
            meta.name = meta.name + " copy"
            meta.created = System.currentTimeMillis()
            saveMeta(dst, meta)
            meta
        } catch (e: Exception) {
            Diag.note("Duplicate failed: " + (e.message ?: ""))
            null
        }
    }

    fun rename(ctx: Context, id: String, name: String) {
        val d = dir(ctx, id)
        val m = loadMeta(d) ?: return
        m.name = name
        saveMeta(d, m)
    }

    // --- atomic writes -----------------------------------------------------

    /** Writes to a temp file, keeps the previous file as .bak until the swap succeeded. */
    fun writeAtomic(target: File, bytes: ByteArray) {
        val tmp = File(target.absolutePath + ".tmp")
        val bak = File(target.absolutePath + ".bak")
        val out = BufferedOutputStream(FileOutputStream(tmp))
        out.use { it.write(bytes) }
        if (target.exists()) {
            bak.delete()
            target.renameTo(bak)
        }
        if (!tmp.renameTo(target)) {
            // Put the old file back rather than losing both.
            if (bak.exists()) bak.renameTo(target)
            throw RuntimeException("Could not replace " + target.name)
        }
        bak.delete()
    }

    // --- point cloud -------------------------------------------------------

    fun pointsFile(projectDir: File): File = File(projectDir, "reconstruction/pointcloud.bin")

    fun writePoints(projectDir: File, data: FloatArray, count: Int, voxelSize: Float) =
        writePoints(projectDir, data, count, voxelSize, null)

    fun writePoints(
        projectDir: File, data: FloatArray, count: Int, voxelSize: Float, normals: FloatArray?
    ) {
        val withNormals = normals != null && normals.size >= count * 3
        val recordSize = if (withNormals) 20 else 16
        val header = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN)
        header.putInt(POINT_MAGIC)
        header.putInt(if (withNormals) 2 else 1)
        header.putInt(count)
        header.putFloat(voxelSize)
        header.putFloat(0f); header.putFloat(0f); header.putFloat(0f)
        header.putInt(recordSize)

        val target = pointsFile(projectDir)
        target.parentFile?.mkdirs()
        val tmp = File(target.absolutePath + ".tmp")
        val out = BufferedOutputStream(FileOutputStream(tmp), 1 shl 16)
        out.use { stream ->
            stream.write(header.array())
            val chunkPoints = 4096
            val buf = ByteBuffer.allocate(chunkPoints * recordSize).order(ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < count) {
                buf.clear()
                val end = minOf(count, i + chunkPoints)
                var j = i
                while (j < end) {
                    val o = j * 6
                    buf.putFloat(data[o])
                    buf.putFloat(data[o + 1])
                    buf.putFloat(data[o + 2])
                    buf.put(((data[o + 3].coerceIn(0f, 1f)) * 255f).toInt().toByte())
                    buf.put(((data[o + 4].coerceIn(0f, 1f)) * 255f).toInt().toByte())
                    buf.put(((data[o + 5].coerceIn(0f, 1f)) * 255f).toInt().toByte())
                    buf.put(0)
                    if (withNormals) {
                        buf.putInt(
                            Normals.encodeOct(
                                normals!![j * 3], normals[j * 3 + 1], normals[j * 3 + 2]
                            )
                        )
                    }
                    j++
                }
                stream.write(buf.array(), 0, (end - i) * recordSize)
                i = end
            }
        }
        val bak = File(target.absolutePath + ".bak")
        if (target.exists()) {
            bak.delete()
            target.renameTo(bak)
        }
        if (!tmp.renameTo(target)) {
            if (bak.exists()) bak.renameTo(target)
            throw RuntimeException("Could not replace pointcloud.bin")
        }
        bak.delete()
    }

    fun readPoints(projectDir: File): PointData? {
        val f = pointsFile(projectDir)
        if (!f.exists()) return null
        return try {
            val input = BufferedInputStream(FileInputStream(f), 1 shl 16)
            input.use { stream ->
                val head = ByteArray(32)
                if (stream.read(head) != 32) return null
                val hb = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN)
                val magic = hb.int
                if (magic != POINT_MAGIC) {
                    Diag.note("pointcloud.bin has an unexpected header")
                    return null
                }
                val version = hb.int
                val count = hb.int
                if (count <= 0) return PointData(FloatArray(0), 0)
                val hasNormals = version >= 2
                val recordSize = if (hasNormals) 20 else 16
                val data = FloatArray(count * 6)
                val normals = if (hasNormals) FloatArray(count * 3) else null
                val chunkPoints = 4096
                val raw = ByteArray(chunkPoints * recordSize)
                var read = 0
                while (read < count) {
                    val want = minOf(chunkPoints, count - read) * recordSize
                    var got = 0
                    while (got < want) {
                        val n = stream.read(raw, got, want - got)
                        if (n <= 0) break
                        got += n
                    }
                    if (got < want) break
                    val bb = ByteBuffer.wrap(raw, 0, got).order(ByteOrder.LITTLE_ENDIAN)
                    var k = 0
                    while (k < got / recordSize) {
                        val o = (read + k) * 6
                        data[o] = bb.float
                        data[o + 1] = bb.float
                        data[o + 2] = bb.float
                        data[o + 3] = (bb.get().toInt() and 0xFF) / 255f
                        data[o + 4] = (bb.get().toInt() and 0xFF) / 255f
                        data[o + 5] = (bb.get().toInt() and 0xFF) / 255f
                        bb.get()
                        if (normals != null) {
                            Normals.decodeOct(bb.int, normals, (read + k) * 3)
                        }
                        k++
                    }
                    read += got / recordSize
                }
                val pd = PointData(data, read)
                if (normals != null && read == count) pd.normals = normals
                pd.computeBounds()
                pd
            }
        } catch (e: Exception) {
            Diag.note("Could not read point cloud: " + (e.message ?: ""))
            null
        }
    }

    // --- surface mesh ------------------------------------------------------

    fun meshFile(projectDir: File): File = File(projectDir, "reconstruction/mesh.bin")

    fun writeMesh(projectDir: File, mesh: Mesh) {
        val target = meshFile(projectDir)
        target.parentFile?.mkdirs()
        val tmp = File(target.absolutePath + ".tmp")
        val out = BufferedOutputStream(FileOutputStream(tmp), 1 shl 16)
        out.use { stream ->
            val header = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            header.putInt(MESH_MAGIC)
            header.putInt(FORMAT_VERSION)
            header.putInt(mesh.vertexCount)
            header.putInt(mesh.triangleCount)
            header.putFloat(mesh.cellSize)
            stream.write(header.array())

            val chunk = 2048
            val vb = ByteBuffer.allocate(chunk * 28).order(ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < mesh.vertexCount) {
                vb.clear()
                val end = minOf(mesh.vertexCount, i + chunk)
                var j = i
                while (j < end) {
                    vb.putFloat(mesh.positions[j * 3])
                    vb.putFloat(mesh.positions[j * 3 + 1])
                    vb.putFloat(mesh.positions[j * 3 + 2])
                    vb.putFloat(mesh.normals[j * 3])
                    vb.putFloat(mesh.normals[j * 3 + 1])
                    vb.putFloat(mesh.normals[j * 3 + 2])
                    vb.put((mesh.colors[j * 3].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    vb.put((mesh.colors[j * 3 + 1].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    vb.put((mesh.colors[j * 3 + 2].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    vb.put(0)
                    j++
                }
                stream.write(vb.array(), 0, (end - i) * 28)
                i = end
            }

            val ib = ByteBuffer.allocate(chunk * 12).order(ByteOrder.LITTLE_ENDIAN)
            i = 0
            while (i < mesh.triangleCount) {
                ib.clear()
                val end = minOf(mesh.triangleCount, i + chunk)
                var j = i
                while (j < end) {
                    ib.putInt(mesh.indices[j * 3])
                    ib.putInt(mesh.indices[j * 3 + 1])
                    ib.putInt(mesh.indices[j * 3 + 2])
                    j++
                }
                stream.write(ib.array(), 0, (end - i) * 12)
                i = end
            }
        }
        val bak = File(target.absolutePath + ".bak")
        if (target.exists()) {
            bak.delete()
            target.renameTo(bak)
        }
        if (!tmp.renameTo(target)) {
            if (bak.exists()) bak.renameTo(target)
            throw RuntimeException("Could not replace mesh.bin")
        }
        bak.delete()
    }

    fun readMesh(projectDir: File): Mesh? {
        val f = meshFile(projectDir)
        if (!f.exists()) return null
        return try {
            val input = BufferedInputStream(FileInputStream(f), 1 shl 16)
            input.use { stream ->
                val head = ByteArray(20)
                if (stream.read(head) != 20) return null
                val hb = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN)
                if (hb.int != MESH_MAGIC) return null
                hb.int
                val vertexCount = hb.int
                val triangleCount = hb.int
                val cellSize = hb.float
                if (vertexCount <= 0 || triangleCount <= 0) return null

                val positions = FloatArray(vertexCount * 3)
                val normals = FloatArray(vertexCount * 3)
                val colors = FloatArray(vertexCount * 3)
                val indices = IntArray(triangleCount * 3)

                val chunk = 2048
                val raw = ByteArray(chunk * 28)
                var read = 0
                while (read < vertexCount) {
                    val want = minOf(chunk, vertexCount - read) * 28
                    if (!readFully(stream, raw, want)) return null
                    val bb = ByteBuffer.wrap(raw, 0, want).order(ByteOrder.LITTLE_ENDIAN)
                    var k = 0
                    while (k < want / 28) {
                        val o = (read + k) * 3
                        positions[o] = bb.float; positions[o + 1] = bb.float; positions[o + 2] = bb.float
                        normals[o] = bb.float; normals[o + 1] = bb.float; normals[o + 2] = bb.float
                        colors[o] = (bb.get().toInt() and 0xFF) / 255f
                        colors[o + 1] = (bb.get().toInt() and 0xFF) / 255f
                        colors[o + 2] = (bb.get().toInt() and 0xFF) / 255f
                        bb.get()
                        k++
                    }
                    read += want / 28
                }

                val rawIdx = ByteArray(chunk * 12)
                read = 0
                while (read < triangleCount) {
                    val want = minOf(chunk, triangleCount - read) * 12
                    if (!readFully(stream, rawIdx, want)) return null
                    val bb = ByteBuffer.wrap(rawIdx, 0, want).order(ByteOrder.LITTLE_ENDIAN)
                    var k = 0
                    while (k < want / 12) {
                        val o = (read + k) * 3
                        indices[o] = bb.int; indices[o + 1] = bb.int; indices[o + 2] = bb.int
                        k++
                    }
                    read += want / 12
                }
                Mesh(positions, normals, colors, indices, vertexCount, triangleCount, cellSize)
            }
        } catch (e: Exception) {
            Diag.note("Could not read mesh: " + (e.message ?: ""))
            null
        }
    }

    private fun readFully(stream: java.io.InputStream, buf: ByteArray, want: Int): Boolean {
        var got = 0
        while (got < want) {
            val n = stream.read(buf, got, want - got)
            if (n <= 0) return false
            got += n
        }
        return true
    }

    // --- gaussian splats ---------------------------------------------------

    fun splatFile(projectDir: File): File = File(projectDir, "reconstruction/splats.bin")

    fun writeSplats(projectDir: File, cloud: GaussianCloud) {
        val target = splatFile(projectDir)
        target.parentFile?.mkdirs()
        val tmp = File(target.absolutePath + ".tmp")
        val out = BufferedOutputStream(FileOutputStream(tmp), 1 shl 16)
        out.use { stream ->
            val header = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            header.putInt(SPLAT_MAGIC)
            header.putInt(FORMAT_VERSION)
            header.putInt(cloud.count)
            stream.write(header.array())
            val chunk = 2048
            val buf = ByteBuffer.allocate(chunk * 44).order(ByteOrder.LITTLE_ENDIAN)
            var i = 0
            while (i < cloud.count) {
                buf.clear()
                val end = minOf(cloud.count, i + chunk)
                var j = i
                while (j < end) {
                    buf.putFloat(cloud.pos[j * 3]); buf.putFloat(cloud.pos[j * 3 + 1]); buf.putFloat(cloud.pos[j * 3 + 2])
                    buf.putFloat(cloud.scale[j * 3]); buf.putFloat(cloud.scale[j * 3 + 1]); buf.putFloat(cloud.scale[j * 3 + 2])
                    buf.putFloat(cloud.rot[j * 4]); buf.putFloat(cloud.rot[j * 4 + 1])
                    buf.putFloat(cloud.rot[j * 4 + 2]); buf.putFloat(cloud.rot[j * 4 + 3])
                    buf.put((cloud.color[j * 3].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    buf.put((cloud.color[j * 3 + 1].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    buf.put((cloud.color[j * 3 + 2].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    buf.put((cloud.opacity[j].coerceIn(0f, 1f) * 255f).toInt().toByte())
                    j++
                }
                stream.write(buf.array(), 0, (end - i) * 44)
                i = end
            }
        }
        val bak = File(target.absolutePath + ".bak")
        if (target.exists()) {
            bak.delete()
            target.renameTo(bak)
        }
        if (!tmp.renameTo(target)) {
            if (bak.exists()) bak.renameTo(target)
            throw RuntimeException("Could not replace splats.bin")
        }
        bak.delete()
    }

    fun readSplats(projectDir: File): GaussianCloud? {
        val f = splatFile(projectDir)
        if (!f.exists()) return null
        return try {
            val input = BufferedInputStream(FileInputStream(f), 1 shl 16)
            input.use { stream ->
                val head = ByteArray(12)
                if (stream.read(head) != 12) return null
                val hb = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN)
                if (hb.int != SPLAT_MAGIC) return null
                hb.int
                val count = hb.int
                if (count <= 0) return null
                val pos = FloatArray(count * 3)
                val scale = FloatArray(count * 3)
                val rot = FloatArray(count * 4)
                val color = FloatArray(count * 3)
                val opacity = FloatArray(count)
                val chunk = 2048
                val raw = ByteArray(chunk * 44)
                var read = 0
                while (read < count) {
                    val want = minOf(chunk, count - read) * 44
                    if (!readFully(stream, raw, want)) return null
                    val bb = ByteBuffer.wrap(raw, 0, want).order(ByteOrder.LITTLE_ENDIAN)
                    var k = 0
                    while (k < want / 44) {
                        val g = read + k
                        pos[g * 3] = bb.float; pos[g * 3 + 1] = bb.float; pos[g * 3 + 2] = bb.float
                        scale[g * 3] = bb.float; scale[g * 3 + 1] = bb.float; scale[g * 3 + 2] = bb.float
                        rot[g * 4] = bb.float; rot[g * 4 + 1] = bb.float
                        rot[g * 4 + 2] = bb.float; rot[g * 4 + 3] = bb.float
                        color[g * 3] = (bb.get().toInt() and 0xFF) / 255f
                        color[g * 3 + 1] = (bb.get().toInt() and 0xFF) / 255f
                        color[g * 3 + 2] = (bb.get().toInt() and 0xFF) / 255f
                        opacity[g] = (bb.get().toInt() and 0xFF) / 255f
                        k++
                    }
                    read += want / 44
                }
                GaussianCloud(count, pos, scale, rot, color, opacity)
            }
        } catch (e: Exception) {
            Diag.note("Could not read splats: " + (e.message ?: ""))
            null
        }
    }

    // --- trajectory --------------------------------------------------------

    fun writeTrajectory(projectDir: File, samples: List<TrajectorySample>) {
        val buf = ByteBuffer.allocate(12 + samples.size * 32).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(TRAJ_MAGIC)
        buf.putInt(FORMAT_VERSION)
        buf.putInt(samples.size)
        for (s in samples) {
            buf.putFloat(s.x); buf.putFloat(s.y); buf.putFloat(s.z)
            buf.putFloat(s.qx); buf.putFloat(s.qy); buf.putFloat(s.qz); buf.putFloat(s.qw)
            buf.putFloat(s.t)
        }
        val f = File(projectDir, "cameras/trajectory.bin")
        f.parentFile?.mkdirs()
        writeAtomic(f, buf.array())
    }

    fun readTrajectory(projectDir: File): List<TrajectorySample> {
        val out = ArrayList<TrajectorySample>()
        val f = File(projectDir, "cameras/trajectory.bin")
        if (!f.exists()) return out
        try {
            val bytes = f.readBytes()
            if (bytes.size < 12) return out
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            if (bb.int != TRAJ_MAGIC) return out
            bb.int
            val n = bb.int
            var i = 0
            while (i < n && bb.remaining() >= 32) {
                out.add(
                    TrajectorySample(
                        bb.float, bb.float, bb.float,
                        bb.float, bb.float, bb.float, bb.float,
                        bb.float
                    )
                )
                i++
            }
        } catch (e: Exception) {
            Diag.note("Could not read trajectory: " + (e.message ?: ""))
        }
        return out
    }

    // --- thumbnails --------------------------------------------------------

    fun saveJpeg(file: File, bitmap: Bitmap, quality: Int) {
        file.parentFile?.mkdirs()
        val out = BufferedOutputStream(FileOutputStream(file))
        out.use { bitmap.compress(Bitmap.CompressFormat.JPEG, quality, it) }
    }

    fun previewFile(projectDir: File): File = File(projectDir, "thumbnails/preview.jpg")

    // --- packaging ---------------------------------------------------------

    fun zipProject(projectDir: File, target: File) {
        target.parentFile?.mkdirs()
        val out = ZipOutputStream(BufferedOutputStream(FileOutputStream(target), 1 shl 16))
        out.use { zip ->
            addToZip(zip, projectDir, "")
        }
    }

    private fun addToZip(zip: ZipOutputStream, dir: File, prefix: String) {
        val files = dir.listFiles() ?: return
        val buf = ByteArray(1 shl 16)
        for (f in files) {
            if (f.name.endsWith(".tmp") || f.name.endsWith(".bak")) continue
            val entryName = if (prefix.isEmpty()) f.name else "$prefix/${f.name}"
            if (f.isDirectory) {
                addToZip(zip, f, entryName)
            } else {
                zip.putNextEntry(ZipEntry(entryName))
                val input = BufferedInputStream(FileInputStream(f), 1 shl 16)
                input.use { stream ->
                    while (true) {
                        val n = stream.read(buf)
                        if (n <= 0) break
                        zip.write(buf, 0, n)
                    }
                }
                zip.closeEntry()
            }
        }
    }

    /** Returns the imported project, or throws with a message worth showing the user. */
    fun importZip(ctx: Context, input: InputStream): ProjectMeta {
        val id = "imp_" + System.currentTimeMillis()
        val dest = dir(ctx, id)
        dest.mkdirs()
        val buf = ByteArray(1 shl 16)
        var entries = 0
        try {
            val zin = ZipInputStream(BufferedInputStream(input, 1 shl 16))
            zin.use { zip ->
                while (true) {
                    val e: ZipEntry = zip.nextEntry ?: break
                    val name = e.name.replace('\\', '/')
                    if (name.contains("..")) throw RuntimeException("Package contains an unsafe path")
                    val outFile = File(dest, name)
                    if (e.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        val os = BufferedOutputStream(FileOutputStream(outFile), 1 shl 16)
                        os.use { stream ->
                            while (true) {
                                val n = zip.read(buf)
                                if (n <= 0) break
                                stream.write(buf, 0, n)
                            }
                        }
                        entries++
                    }
                    zip.closeEntry()
                }
            }
        } catch (e: Exception) {
            dest.deleteRecursively()
            throw RuntimeException("This file could not be unpacked: " + (e.message ?: "unknown error"))
        }
        if (entries == 0) {
            dest.deleteRecursively()
            throw RuntimeException("The package was empty")
        }
        // Some tools wrap the package in one extra folder. Unwrap it.
        if (!File(dest, "project.json").exists()) {
            val children = dest.listFiles()
            if (children != null && children.size == 1 && children[0].isDirectory &&
                File(children[0], "project.json").exists()
            ) {
                val inner = children[0]
                val moved = File(dest.parentFile, id + "_inner")
                inner.renameTo(moved)
                dest.deleteRecursively()
                moved.renameTo(dest)
            }
        }
        val meta = loadMeta(dest)
        if (meta == null) {
            dest.deleteRecursively()
            throw RuntimeException("No project.json inside the package")
        }
        if (meta.formatVersion > FORMAT_VERSION) {
            dest.deleteRecursively()
            throw RuntimeException("This project was made by a newer version of the app")
        }
        if (!pointsFile(dest).exists()) {
            dest.deleteRecursively()
            throw RuntimeException("The package has no reconstruction data")
        }
        meta.id = id
        meta.name = meta.name + " (imported)"
        saveMeta(dest, meta)
        return meta
    }

    // --- camera poses ------------------------------------------------------

    fun posesFile(projectDir: File): File = File(projectDir, "cameras/poses.json")

    fun loadPoses(projectDir: File): MutableList<SavedPose> {
        val out = ArrayList<SavedPose>()
        val f = posesFile(projectDir)
        if (!f.exists()) return out
        try {
            val arr = JSONObject(f.readText()).optJSONArray("poses") ?: return out
            for (i in 0 until arr.length()) {
                out.add(SavedPose.fromJson(arr.getJSONObject(i)))
            }
        } catch (e: Exception) {
            Diag.note("Could not read poses: " + (e.message ?: ""))
        }
        return out
    }

    fun savePoses(projectDir: File, poses: List<SavedPose>) {
        val arr = JSONArray()
        for (p in poses) arr.put(p.toJson())
        val o = JSONObject()
        o.put("poses", arr)
        val f = posesFile(projectDir)
        f.parentFile?.mkdirs()
        writeAtomic(f, o.toString(1).toByteArray())
    }
}
