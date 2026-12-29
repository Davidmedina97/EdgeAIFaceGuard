package com.example.edgeaifaceguard

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector
import com.google.mediapipe.tasks.components.containers.Detection
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class FrameAnalysisResult(
    val faceDetected: Boolean,
    val boundingBox: RectF?,
    val srcWidth: Int,
    val srcHeight: Int,
    val avgProbReal: Float,
    val isReal: Boolean,
    val hasReference: Boolean,
    val cosineSimilarity: Float?,
    val isMatch: Boolean,
    val bufferCount: Int,
    val bufferCapacity: Int,
    val detMs: Float,
    val dfMs: Float,
    val idMs: Float,
    val totalMs: Float,
    val referenceJustCaptured: Boolean = false
)

class EdgeAiEngine(context: Context) {

    companion object {
        private const val DETECTOR_MODEL = "blaze_face_short_range.tflite"
        private const val DEEPFAKE_MODEL = "mobilenetv3large_robust_sbi_fp16.tflite"
        private const val IDENTITY_MODEL = "ghostfacenet_fp16.tflite"

        const val DEEPFAKE_THRESH = 0.3795f
        const val IDENTITY_THRESH = 0.2797f
        const val TEMPORAL_WINDOW = 10
        const val ID_EVERY_N_FRAMES = 5
    }

    private val faceDetector: FaceDetector
    private val dfInterpreter: Interpreter
    private val idInterpreter: Interpreter

    // Buffers reutilizables (evitan presión en el GC a 30+ FPS)
    private val dfPixels = IntArray(224 * 224)
    private val dfInputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 224 * 224 * 3).order(ByteOrder.nativeOrder())
    private val dfOutput = Array(1) { FloatArray(1) }

    private val idPixels = IntArray(112 * 112)
    private val idInputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 112 * 112 * 3).order(ByteOrder.nativeOrder())
    private val idOutput = Array(1) { FloatArray(512) }

    // Estado temporal y biométrico
    private val probBuffer = ArrayDeque<Float>(TEMPORAL_WINDOW)
    private var frameCount = 0
    private var refEmbedding: FloatArray? = null
    private var lastCosSim: Float? = null
    private var lastIdMs = 0f

    @Volatile
    private var captureRefRequested = false

    init {
        val baseOptions = BaseOptions.builder()
            .setModelAssetBuffer(loadModelFile(context, DETECTOR_MODEL))
            .build()
        val detOptions = FaceDetector.FaceDetectorOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setMinDetectionConfidence(0.6f)
            .build()
        faceDetector = FaceDetector.createFromOptions(context, detOptions)

        val tfliteOpts = Interpreter.Options().apply {
            setNumThreads(4)
        }
        dfInterpreter = Interpreter(loadModelFile(context, DEEPFAKE_MODEL), tfliteOpts)
        idInterpreter = Interpreter(loadModelFile(context, IDENTITY_MODEL), tfliteOpts)
    }

    fun requestReferenceCapture() {
        captureRefRequested = true
    }

    fun clearReference() {
        refEmbedding = null
        lastCosSim = null
        lastIdMs = 0f
    }

    fun registerReferenceFromBitmap(bitmap: Bitmap): Boolean {
        val mpImage = BitmapImageBuilder(bitmap).build()
        val detResult = faceDetector.detect(mpImage)
        val detections = detResult.detections()
        if (detections.isEmpty()) return false

        val bestDet = detections.maxByOrNull { it.categories().firstOrNull()?.score() ?: 0f }
            ?: return false
        val alignedCrop = cropAlignedFace(bitmap, bestDet) ?: return false

        val emb = extractIdentityEmbedding(alignedCrop)
        if (alignedCrop != bitmap) alignedCrop.recycle()

        refEmbedding = emb
        lastCosSim = null
        return true
    }


    fun resetBuffer() {
        probBuffer.clear()
    }

    fun processFrame(uprightBitmap: Bitmap): FrameAnalysisResult {
        val tStart = System.nanoTime()
        val srcW = uprightBitmap.width
        val srcH = uprightBitmap.height

        // 1. Detección facial con MediaPipe BlazeFace
        val tDet0 = System.nanoTime()
        val mpImage = BitmapImageBuilder(uprightBitmap).build()
        val detResult = faceDetector.detect(mpImage)
        val detMs = (System.nanoTime() - tDet0) / 1_000_000f

        val detections = detResult.detections()
        if (detections.isEmpty()) {
            probBuffer.clear()
            val totalMs = (System.nanoTime() - tStart) / 1_000_000f
            return FrameAnalysisResult(
                faceDetected = false,
                boundingBox = null,
                srcWidth = srcW,
                srcHeight = srcH,
                avgProbReal = 0.5f,
                isReal = true,
                hasReference = refEmbedding != null,
                cosineSimilarity = null,
                isMatch = false,
                bufferCount = 0,
                bufferCapacity = TEMPORAL_WINDOW,
                detMs = detMs,
                dfMs = 0f,
                idMs = lastIdMs,
                totalMs = totalMs
            )
        }

        val bestDet = detections.maxByOrNull { it.categories().firstOrNull()?.score() ?: 0f }!!
        val bbox = bestDet.boundingBox()

        // 2. Rama Deepfake (recorte 1.3x + Temporal Pooling)
        var dfMs = 0f
        val dfCrop = cropSquare(uprightBitmap, bbox, scale = 1.3f)
        if (dfCrop != null) {
            val tDf0 = System.nanoTime()
            val probReal = predictDeepfake(dfCrop)
            dfMs = (System.nanoTime() - tDf0) / 1_000_000f
            if (dfCrop != uprightBitmap) dfCrop.recycle()

            if (probBuffer.size >= TEMPORAL_WINDOW) probBuffer.removeFirst()
            probBuffer.addLast(probReal)
        }

        val avgProbReal = if (probBuffer.isNotEmpty()) probBuffer.average().toFloat() else 0.5f
        val isReal = avgProbReal >= DEEPFAKE_THRESH

        // 3. Rama Verificación Facial (registro bajo demanda o cada N frames)
        var capturedNow = false
        val needIdRun = captureRefRequested ||
                (refEmbedding != null && frameCount % ID_EVERY_N_FRAMES == 0)

        if (needIdRun) {
            val alignedCrop = cropAlignedFace(uprightBitmap, bestDet)
            if (alignedCrop != null) {
                val tId0 = System.nanoTime()
                val liveEmb = extractIdentityEmbedding(alignedCrop)
                lastIdMs = (System.nanoTime() - tId0) / 1_000_000f
                if (alignedCrop != uprightBitmap) alignedCrop.recycle()

                if (captureRefRequested) {
                    refEmbedding = liveEmb
                    lastCosSim = 1.0f
                    captureRefRequested = false
                    capturedNow = true
                } else {
                    refEmbedding?.let { ref ->
                        lastCosSim = dotProduct(ref, liveEmb)
                    }
                }
            }
        }

        frameCount++
        val totalMs = (System.nanoTime() - tStart) / 1_000_000f
        val sim = lastCosSim
        val isMatch = sim != null && sim >= IDENTITY_THRESH

        return FrameAnalysisResult(
            faceDetected = true,
            boundingBox = bbox,
            srcWidth = srcW,
            srcHeight = srcH,
            avgProbReal = avgProbReal,
            isReal = isReal,
            hasReference = refEmbedding != null,
            cosineSimilarity = sim,
            isMatch = isMatch,
            bufferCount = probBuffer.size,
            bufferCapacity = TEMPORAL_WINDOW,
            detMs = detMs,
            dfMs = dfMs,
            idMs = lastIdMs,
            totalMs = totalMs,
            referenceJustCaptured = capturedNow
        )
    }

    private fun cropSquare(src: Bitmap, bbox: RectF, scale: Float): Bitmap? {
        val wImg = src.width
        val hImg = src.height
        val cx = bbox.centerX()
        val cy = bbox.centerY()
        val side = max(bbox.width(), bbox.height()) * scale

        val x1 = max(0, (cx - side / 2f).toInt())
        val y1 = max(0, (cy - side / 2f).toInt())
        val x2 = min(wImg, (cx + side / 2f).toInt())
        val y2 = min(hImg, (cy + side / 2f).toInt())

        val cw = x2 - x1
        val ch = y2 - y1
        if (cw <= 1 || ch <= 1) return null
        return Bitmap.createBitmap(src, x1, y1, cw, ch)
    }

    private fun cropAlignedFace(src: Bitmap, detection: Detection): Bitmap? {
        val crop = cropSquare(src, detection.boundingBox(), scale = 1.05f) ?: return null
        val keypoints = detection.keypoints().orElse(emptyList())
        if (keypoints.size < 2) return crop

        val wImg = src.width.toFloat()
        val hImg = src.height.toFloat()
        var x1 = keypoints[0].x() * wImg
        var y1 = keypoints[0].y() * hImg
        var x2 = keypoints[1].x() * wImg
        var y2 = keypoints[1].y() * hImg

        if (x1 > x2) {
            val tx = x1; val ty = y1
            x1 = x2; y1 = y2
            x2 = tx; y2 = ty
        }

        val angleDeg = Math.toDegrees(atan2((y2 - y1).toDouble(), (x2 - x1).toDouble())).toFloat()
        if (abs(angleDeg) < 1.5f || abs(angleDeg) >= 40f) return crop

        val matrix = Matrix().apply {
            // Rotación inversa para nivelar los ojos horizontalmente
            postRotate(-angleDeg, crop.width / 2f, crop.height / 2f)
        }
        val rotated = Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, matrix, true)
        if (rotated != crop) crop.recycle()
        return rotated
    }

    private fun predictDeepfake(crop: Bitmap): Float {
        val resized = Bitmap.createScaledBitmap(crop, 224, 224, true)
        resized.getPixels(dfPixels, 0, 224, 0, 0, 224, 224)
        if (resized != crop) resized.recycle()

        dfInputBuffer.rewind()
        for (px in dfPixels) {
            // MobileNetV3Large incluye preprocesamiento interno [0, 255]
            dfInputBuffer.putFloat(((px shr 16) and 0xFF).toFloat())
            dfInputBuffer.putFloat(((px shr 8) and 0xFF).toFloat())
            dfInputBuffer.putFloat((px and 0xFF).toFloat())
        }

        dfInterpreter.run(dfInputBuffer, dfOutput)
        return dfOutput[0][0]
    }

    private fun extractIdentityEmbedding(alignedCrop: Bitmap): FloatArray {
        val resized = Bitmap.createScaledBitmap(alignedCrop, 112, 112, true)
        resized.getPixels(idPixels, 0, 112, 0, 0, 112, 112)
        if (resized != alignedCrop) resized.recycle()

        idInputBuffer.rewind()
        for (px in idPixels) {
            // Normalización [-1, 1] de GhostFaceNet-V1
            val r = (((px shr 16) and 0xFF) - 127.5f) * 0.0078125f
            val g = (((px shr 8) and 0xFF) - 127.5f) * 0.0078125f
            val b = ((px and 0xFF) - 127.5f) * 0.0078125f
            idInputBuffer.putFloat(r)
            idInputBuffer.putFloat(g)
            idInputBuffer.putFloat(b)
        }

        idInterpreter.run(idInputBuffer, idOutput)
        val raw = idOutput[0]
        var normSq = 0f
        for (v in raw) normSq += v * v
        val norm = sqrt(normSq) + 1e-8f
        return FloatArray(raw.size) { i -> raw[i] / norm }
    }

    private fun dotProduct(a: FloatArray, b: FloatArray): Float {
        var sum = 0f
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            return fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.length)
        }
    }

    fun close() {
        faceDetector.close()
        dfInterpreter.close()
        idInterpreter.close()
    }
}