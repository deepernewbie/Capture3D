package com.vibeforge.capture3d

import kotlin.math.sqrt

/**
 * Mesh fairing.
 *
 * Plain Laplacian smoothing shrinks a model a little more with every iteration, so a
 * scanned room slowly deflates. Taubin smoothing alternates a positive step with a
 * slightly larger negative one, which removes high frequency noise while leaving the
 * overall size essentially where it started.
 */
object Smoothing {

    fun taubin(mesh: Mesh, iterations: Int, lambda: Float = 0.55f, mu: Float = -0.58f): Mesh {
        if (mesh.vertexCount == 0 || iterations <= 0) return mesh

        // Adjacency in compressed row form: counts, then offsets, then the neighbours.
        val counts = IntArray(mesh.vertexCount)
        val triangles = mesh.triangleCount
        for (t in 0 until triangles) {
            val a = mesh.indices[t * 3]
            val b = mesh.indices[t * 3 + 1]
            val c = mesh.indices[t * 3 + 2]
            counts[a] += 2; counts[b] += 2; counts[c] += 2
        }
        val offsets = IntArray(mesh.vertexCount + 1)
        var running = 0
        for (v in 0 until mesh.vertexCount) {
            offsets[v] = running
            running += counts[v]
        }
        offsets[mesh.vertexCount] = running
        val neighbours = IntArray(running)
        val cursor = offsets.copyOf()
        for (t in 0 until triangles) {
            val a = mesh.indices[t * 3]
            val b = mesh.indices[t * 3 + 1]
            val c = mesh.indices[t * 3 + 2]
            neighbours[cursor[a]++] = b; neighbours[cursor[a]++] = c
            neighbours[cursor[b]++] = a; neighbours[cursor[b]++] = c
            neighbours[cursor[c]++] = a; neighbours[cursor[c]++] = b
        }

        var current = mesh.positions.copyOf()
        var next = FloatArray(current.size)

        for (pass in 0 until iterations * 2) {
            val factor = if (pass % 2 == 0) lambda else mu
            for (v in 0 until mesh.vertexCount) {
                val start = offsets[v]
                val end = offsets[v + 1]
                val n = end - start
                if (n == 0) {
                    next[v * 3] = current[v * 3]
                    next[v * 3 + 1] = current[v * 3 + 1]
                    next[v * 3 + 2] = current[v * 3 + 2]
                    continue
                }
                var sx = 0f; var sy = 0f; var sz = 0f
                for (k in start until end) {
                    val nb = neighbours[k] * 3
                    sx += current[nb]; sy += current[nb + 1]; sz += current[nb + 2]
                }
                val inv = 1f / n
                val vx = current[v * 3]; val vy = current[v * 3 + 1]; val vz = current[v * 3 + 2]
                next[v * 3] = vx + factor * (sx * inv - vx)
                next[v * 3 + 1] = vy + factor * (sy * inv - vy)
                next[v * 3 + 2] = vz + factor * (sz * inv - vz)
            }
            val swap = current
            current = next
            next = swap
        }

        val normals = areaWeightedNormals(current, mesh.indices, mesh.vertexCount, mesh.triangleCount, mesh.normals)
        return Mesh(
            current, normals, mesh.colors, mesh.indices,
            mesh.vertexCount, mesh.triangleCount, mesh.cellSize
        )
    }

    /**
     * Face normals summed per vertex, weighted by triangle area because larger faces
     * describe the surface more reliably than slivers. Each face is aligned with the
     * original field gradient first, since marching tetrahedra does not guarantee a
     * consistent winding.
     */
    fun areaWeightedNormals(
        positions: FloatArray, indices: IntArray, vertexCount: Int, triangleCount: Int,
        reference: FloatArray?
    ): FloatArray {
        val out = FloatArray(vertexCount * 3)
        for (t in 0 until triangleCount) {
            val ia = indices[t * 3] * 3
            val ib = indices[t * 3 + 1] * 3
            val ic = indices[t * 3 + 2] * 3
            val ux = positions[ib] - positions[ia]
            val uy = positions[ib + 1] - positions[ia + 1]
            val uz = positions[ib + 2] - positions[ia + 2]
            val vx = positions[ic] - positions[ia]
            val vy = positions[ic + 1] - positions[ia + 1]
            val vz = positions[ic + 2] - positions[ia + 2]
            var cx = uy * vz - uz * vy
            var cy = uz * vx - ux * vz
            var cz = ux * vy - uy * vx
            if (reference != null) {
                val rx = reference[ia] + reference[ib] + reference[ic]
                val ry = reference[ia + 1] + reference[ib + 1] + reference[ic + 1]
                val rz = reference[ia + 2] + reference[ib + 2] + reference[ic + 2]
                if (cx * rx + cy * ry + cz * rz < 0f) {
                    cx = -cx; cy = -cy; cz = -cz
                }
            }
            out[ia] += cx; out[ia + 1] += cy; out[ia + 2] += cz
            out[ib] += cx; out[ib + 1] += cy; out[ib + 2] += cz
            out[ic] += cx; out[ic + 1] += cy; out[ic + 2] += cz
        }
        for (v in 0 until vertexCount) {
            val x = out[v * 3]; val y = out[v * 3 + 1]; val z = out[v * 3 + 2]
            val len = sqrt(x * x + y * y + z * z)
            if (len > 1e-9f) {
                out[v * 3] = x / len; out[v * 3 + 1] = y / len; out[v * 3 + 2] = z / len
            } else if (reference != null) {
                out[v * 3] = reference[v * 3]
                out[v * 3 + 1] = reference[v * 3 + 1]
                out[v * 3 + 2] = reference[v * 3 + 2]
            } else {
                out[v * 3] = 0f; out[v * 3 + 1] = 1f; out[v * 3 + 2] = 0f
            }
        }
        return out
    }
}
