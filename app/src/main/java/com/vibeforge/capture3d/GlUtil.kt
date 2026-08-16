package com.vibeforge.capture3d

import android.opengl.GLES11Ext
import android.opengl.GLES20
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

object GlUtil {

    fun directFloatBuffer(floats: Int): FloatBuffer {
        val bb = ByteBuffer.allocateDirect(floats * 4)
        bb.order(ByteOrder.nativeOrder())
        return bb.asFloatBuffer()
    }

    fun bufferOf(data: FloatArray): FloatBuffer {
        val fb = directFloatBuffer(data.size)
        fb.put(data)
        fb.position(0)
        return fb
    }

    fun compile(type: Int, src: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(shader)
            GLES20.glDeleteShader(shader)
            throw RuntimeException("Shader failed to compile: $log")
        }
        return shader
    }

    fun program(vertexSrc: String, fragmentSrc: String): Int {
        val vs = compile(GLES20.GL_VERTEX_SHADER, vertexSrc)
        val fs = compile(GLES20.GL_FRAGMENT_SHADER, fragmentSrc)
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, vs)
        GLES20.glAttachShader(p, fs)
        GLES20.glLinkProgram(p)
        val ok = IntArray(1)
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(p)
            GLES20.glDeleteProgram(p)
            throw RuntimeException("Program failed to link: $log")
        }
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        return p
    }

    fun createExternalTexture(): Int {
        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        val id = ids[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, id)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, 0)
        return id
    }

    fun createBuffer(): Int {
        val ids = IntArray(1)
        GLES20.glGenBuffers(1, ids, 0)
        return ids[0]
    }

    fun note(tag: String) {
        val e = GLES20.glGetError()
        if (e != GLES20.GL_NO_ERROR) Diag.note("GL error $e at $tag")
    }

    // Shared shader sources -------------------------------------------------

    const val BACKGROUND_VS = """
        attribute vec4 a_Position;
        attribute vec2 a_TexCoord;
        varying vec2 v_TexCoord;
        void main() {
            gl_Position = a_Position;
            v_TexCoord = a_TexCoord;
        }
    """

    const val BACKGROUND_FS = """
        #extension GL_OES_EGL_image_external : require
        precision mediump float;
        varying vec2 v_TexCoord;
        uniform samplerExternalOES u_Texture;
        void main() {
            gl_FragColor = texture2D(u_Texture, v_TexCoord);
        }
    """

    const val POINT_VS = """
        uniform mat4 u_MVP;
        uniform float u_PointScale;
        attribute vec4 a_Position;
        attribute vec3 a_Color;
        varying vec3 v_Color;
        varying float v_Depth;
        void main() {
            vec4 clip = u_MVP * a_Position;
            gl_Position = clip;
            float w = max(clip.w, 0.05);
            gl_PointSize = clamp(u_PointScale / w, 1.5, 26.0);
            v_Color = a_Color;
            v_Depth = w;
        }
    """

    const val POINT_FS = """
        precision mediump float;
        varying vec3 v_Color;
        varying float v_Depth;
        uniform float u_Alpha;
        uniform vec3 u_Fog;
        uniform float u_FogStart;
        uniform float u_FogRange;
        void main() {
            vec2 d = gl_PointCoord - vec2(0.5, 0.5);
            if (dot(d, d) > 0.25) discard;
            float f = clamp((v_Depth - u_FogStart) / max(u_FogRange, 0.001), 0.0, 0.65);
            gl_FragColor = vec4(mix(v_Color, u_Fog, f), u_Alpha);
        }
    """

    /** Sets the haze uniforms on a bound point program. */
    fun setFog(program: Int, r: Float, g: Float, b: Float, start: Float, range: Float) {
        GLES20.glUniform3f(GLES20.glGetUniformLocation(program, "u_Fog"), r, g, b)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "u_FogStart"), start)
        GLES20.glUniform1f(GLES20.glGetUniformLocation(program, "u_FogRange"), range)
    }

    const val MESH_VS = """
        uniform mat4 u_MVP;
        attribute vec4 a_Position;
        attribute vec3 a_Normal;
        attribute vec3 a_Color;
        varying vec3 v_Color;
        varying vec3 v_Normal;
        varying float v_Depth;
        void main() {
            vec4 clip = u_MVP * a_Position;
            gl_Position = clip;
            v_Depth = max(clip.w, 0.05);
            v_Normal = a_Normal;
            v_Color = a_Color;
        }
    """

    const val MESH_FS = """
        precision mediump float;
        varying vec3 v_Color;
        varying vec3 v_Normal;
        varying float v_Depth;
        uniform vec3 u_Light;
        uniform vec3 u_Fog;
        uniform float u_FogStart;
        uniform float u_FogRange;
        void main() {
            vec3 n = normalize(v_Normal);
            // Captured surfaces are thin shells, so light both faces.
            float lambert = abs(dot(n, normalize(u_Light)));
            float shade = 0.30 + 0.70 * lambert;
            float f = clamp((v_Depth - u_FogStart) / max(u_FogRange, 0.001), 0.0, 0.65);
            gl_FragColor = vec4(mix(v_Color * shade, u_Fog, f), 1.0);
        }
    """

    const val LINE_VS = """
        uniform mat4 u_MVP;
        attribute vec4 a_Position;
        void main() {
            gl_Position = u_MVP * a_Position;
            gl_PointSize = 8.0;
        }
    """

    const val LINE_FS = """
        precision mediump float;
        uniform vec4 u_Color;
        void main() {
            gl_FragColor = u_Color;
        }
    """
}
