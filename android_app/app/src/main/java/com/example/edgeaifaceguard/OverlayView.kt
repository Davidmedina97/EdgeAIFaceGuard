package com.example.edgeaifaceguard

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var result: FrameAnalysisResult? = null

    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(115, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 4f
        pathEffect = DashPathEffect(floatArrayOf(18f, 12f), 0f)
    }

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 7f
    }

    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 15, 15, 15)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 42f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val mappedRect = RectF()
    private val guideRect = RectF()

    fun updateResult(newResult: FrameAnalysisResult) {
        result = newResult
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        // Óvalo guía frontal centrado (ayuda a mantener pose frontal estable)
        val ovalW = width * 0.62f
        val ovalH = ovalW * 1.28f
        val cx = width / 2f
        val cy = height * 0.44f
        guideRect.set(cx - ovalW / 2f, cy - ovalH / 2f, cx + ovalW / 2f, cy + ovalH / 2f)
        canvas.drawOval(guideRect, guidePaint)

        val res = result ?: return
        val box = res.boundingBox ?: return
        if (!res.faceDetected || res.srcWidth <= 0 || res.srcHeight <= 0) return

        // Mapeo exacto para PreviewView ScaleType.FILL_CENTER
        val scale = max(width.toFloat() / res.srcWidth, height.toFloat() / res.srcHeight)
        val dx = (width - res.srcWidth * scale) / 2f
        val dy = (height - res.srcHeight * scale) / 2f

        mappedRect.set(
            box.left * scale + dx,
            box.top * scale + dy,
            box.right * scale + dx,
            box.bottom * scale + dy
        )

        val green = Color.rgb(0, 220, 90)
        val red = Color.rgb(245, 50, 50)
        val orange = Color.rgb(255, 165, 0)
        val yellow = Color.rgb(255, 220, 60)

        val dfColor = if (res.isReal) green else red
        boxPaint.color = dfColor
        canvas.drawRoundRect(mappedRect, 14f, 14f, boxPaint)

        // Etiqueta superior: Deepfake
        val dfText = "${if (res.isReal) "REAL" else "FAKE"} (p=${String.format("%.2f", res.avgProbReal)})"
        drawLabel(canvas, dfText, mappedRect.left, max(70f, mappedRect.top - 18f), dfColor)

        // Etiqueta inferior: Identidad
        val (idText, idColor) = when {
            !res.hasReference -> "ID: Tap 'Register Face'" to yellow
            res.cosineSimilarity == null -> "ID: Verifying..." to Color.LTGRAY
            res.isMatch -> "ID: MATCH (cos=${String.format("%.2f", res.cosineSimilarity)})" to green
            else -> "ID: NO MATCH (cos=${String.format("%.2f", res.cosineSimilarity)})" to orange
        }
        drawLabel(canvas, idText, mappedRect.left, mappedRect.bottom + 54f, idColor)
    }

    private fun drawLabel(canvas: Canvas, text: String, x: Float, baselineY: Float, color: Int) {
        val textW = textPaint.measureText(text)
        val pad = 12f
        val rect = RectF(x - pad, baselineY - 40f, x + textW + pad, baselineY + 12f)
        canvas.drawRoundRect(rect, 10f, 10f, badgeBgPaint)
        textPaint.color = color
        canvas.drawText(text, x, baselineY, textPaint)
    }
}