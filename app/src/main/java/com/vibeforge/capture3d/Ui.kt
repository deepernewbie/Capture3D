package com.vibeforge.capture3d

import android.app.Activity
import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.File

/** Shared colours, spacing and small view factories. All UI is built in code. */
object Ui {
    val BG = Color.parseColor("#0B0E13")
    val CARD = Color.parseColor("#161B23")
    val CARD2 = Color.parseColor("#1F2630")
    val ACCENT = Color.parseColor("#4DA3FF")
    val TEXT = Color.parseColor("#ECEFF4")
    val DIM = Color.parseColor("#8E9AAB")
    val GOOD = Color.parseColor("#4CD07A")
    val WARN = Color.parseColor("#FFB454")
    val BAD = Color.parseColor("#FF6B6B")

    fun dp(ctx: Context, v: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), ctx.resources.displayMetrics
        ).toInt()

    fun rounded(color: Int, radiusDp: Float, ctx: Context): GradientDrawable {
        val d = GradientDrawable()
        d.setColor(color)
        d.cornerRadius = dp(ctx, radiusDp.toInt()).toFloat()
        return d
    }

    fun column(ctx: Context): LinearLayout {
        val l = LinearLayout(ctx)
        l.orientation = LinearLayout.VERTICAL
        return l
    }

    fun row(ctx: Context): LinearLayout {
        val l = LinearLayout(ctx)
        l.orientation = LinearLayout.HORIZONTAL
        return l
    }

    fun heading(ctx: Context, s: String): TextView {
        val t = TextView(ctx)
        t.text = s
        t.textSize = 26f
        t.setTextColor(TEXT)
        t.typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        t.letterSpacing = 0.02f
        return t
    }

    fun label(ctx: Context, s: String): TextView {
        val t = TextView(ctx)
        t.text = s
        t.textSize = 12f
        t.setTextColor(DIM)
        t.letterSpacing = 0.14f
        t.typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        return t
    }

    fun body(ctx: Context, s: String): TextView {
        val t = TextView(ctx)
        t.text = s
        t.textSize = 15f
        t.setTextColor(TEXT)
        return t
    }

    fun small(ctx: Context, s: String): TextView {
        val t = TextView(ctx)
        t.text = s
        t.textSize = 13f
        t.setTextColor(DIM)
        return t
    }

    fun card(ctx: Context): LinearLayout {
        val l = column(ctx)
        l.background = rounded(CARD, 14f, ctx)
        val p = dp(ctx, 14)
        l.setPadding(p, p, p, p)
        return l
    }

    fun button(ctx: Context, text: String, primary: Boolean, onClick: () -> Unit): Button {
        val b = Button(ctx)
        b.text = text
        b.isAllCaps = false
        b.textSize = 15f
        b.setTextColor(if (primary) Color.BLACK else TEXT)
        b.background = rounded(if (primary) ACCENT else CARD2, 12f, ctx)
        b.stateListAnimator = null
        b.setPadding(dp(ctx, 18), dp(ctx, 10), dp(ctx, 18), dp(ctx, 10))
        b.setOnClickListener { onClick() }
        return b
    }

    fun spacer(ctx: Context, h: Int): View {
        val v = View(ctx)
        v.layoutParams = LinearLayout.LayoutParams(1, dp(ctx, h))
        return v
    }

    fun lp(w: Int, h: Int, marginDp: Int, ctx: Context): LinearLayout.LayoutParams {
        val p = LinearLayout.LayoutParams(w, h)
        val m = dp(ctx, marginDp)
        p.setMargins(m, m, m, m)
        return p
    }

    fun weightedRow(ctx: Context, vararg views: View): LinearLayout {
        val r = row(ctx)
        for (v in views) {
            val p = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            p.setMargins(dp(ctx, 4), dp(ctx, 4), dp(ctx, 4), dp(ctx, 4))
            r.addView(v, p)
        }
        r.gravity = Gravity.CENTER_VERTICAL
        return r
    }

    fun toast(ctx: Context, s: String) {
        Toast.makeText(ctx, s, Toast.LENGTH_SHORT).show()
    }
}

/** Collects non-fatal problems so they can be shown on screen instead of vanishing. */
object Diag {
    private val lines = ArrayList<String>()

    @Synchronized
    fun note(s: String) {
        if (lines.size > 40) lines.removeAt(0)
        lines.add(s)
    }

    @Synchronized
    fun last(): String = if (lines.isEmpty()) "" else lines[lines.size - 1]

    @Synchronized
    fun dump(): String = lines.joinToString("\n")

    @Synchronized
    fun clear() = lines.clear()
}

object Crash {
    fun install(activity: Activity) {
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching {
                val body = android.util.Log.getStackTraceString(error) + "\n\n--- diagnostics ---\n" + Diag.dump()
                File(activity.filesDir, "last-crash.txt").writeText(body)
            }
            previous?.uncaughtException(thread, error)
        }
    }

    fun read(activity: Activity): String? {
        val f = File(activity.filesDir, "last-crash.txt")
        if (!f.exists()) return null
        return runCatching { f.readText() }.getOrNull()
    }

    fun clear(activity: Activity) {
        runCatching { File(activity.filesDir, "last-crash.txt").delete() }
    }
}
