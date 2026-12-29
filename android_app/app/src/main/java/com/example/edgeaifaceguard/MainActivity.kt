package com.example.edgeaifaceguard

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.os.Debug
import android.util.Size
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.example.edgeaifaceguard.databinding.ActivityMainBinding
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private var engine: EdgeAiEngine? = null
    private var lensFacing: Int = CameraSelector.LENS_FACING_FRONT

    // Estado del Benchmark automático (5 segundos)
    @Volatile private var isBenchmarking = false
    private var benchStartMs = 0L
    private var benchCount = 0
    private val bDet = mutableListOf<Float>()
    private val bDf = mutableListOf<Float>()
    private val bId = mutableListOf<Float>()
    private val bTotal = mutableListOf<Float>()
    private val bFps = mutableListOf<Float>()
    private val bRam = mutableListOf<Float>()
    private val bProb = mutableListOf<Float>()
    private val bCos = mutableListOf<Float>()

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
    }

    // Selector de foto de referencia desde la galería
    private val pickPhotoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) loadReferenceFromUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()

        cameraExecutor.execute {
            engine = EdgeAiEngine(applicationContext)
            runOnUiThread {
                binding.tvTelemetry.text = "Models loaded (FP16: 13.65 MB). Starting camera..."
                checkCameraPermissionAndStart()
            }
        }

        binding.btnRegister.setOnClickListener {
            engine?.requestReferenceCapture()
            Toast.makeText(this, "Hold face inside oval to register...", Toast.LENGTH_SHORT).show()
        }

        binding.btnLoadPhoto.setOnClickListener {
            pickPhotoLauncher.launch("image/*")
        }

        binding.btnSwitchCam.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                CameraSelector.LENS_FACING_BACK
            } else {
                CameraSelector.LENS_FACING_FRONT
            }
            engine?.resetBuffer()
            startCamera()
        }

        binding.btnBenchmark.setOnClickListener {
            if (!isBenchmarking) startBenchmark()
        }

        binding.btnClearRef.setOnClickListener {
            engine?.clearReference()
            Toast.makeText(this, "Reference cleared", Toast.LENGTH_SHORT).show()
        }
    }

    private fun loadReferenceFromUri(uri: Uri) {
        cameraExecutor.execute {
            try {
                val source = ImageDecoder.createSource(contentResolver, uri)
                val bitmap = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = true
                }
                val ok = engine?.registerReferenceFromBitmap(bitmap) ?: false
                bitmap.recycle()
                runOnUiThread {
                    val msg = if (ok) "Gallery reference registered!" else "No face detected in photo."
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Error loading photo: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun startBenchmark() {
        bDet.clear(); bDf.clear(); bId.clear(); bTotal.clear()
        bFps.clear(); bRam.clear(); bProb.clear(); bCos.clear()
        benchStartMs = System.currentTimeMillis()
        isBenchmarking = true
        binding.btnBenchmark.isEnabled = false
        binding.btnBenchmark.text = "Recording (5s)..."
    }

    private fun finishBenchmark() {
        isBenchmarking = false
        benchCount++

        val n = bTotal.size
        if (n == 0) {
            runOnUiThread {
                binding.btnBenchmark.isEnabled = true
                binding.btnBenchmark.text = "Benchmark (5s)"
                Toast.makeText(this, "No face frames captured during benchmark.", Toast.LENGTH_LONG).show()
            }
            return
        }

        val detAvg = bDet.average()
        val dfAvg = bDf.average()
        val idAvg = if (bId.isNotEmpty()) bId.average() else 0.0
        val totalAvg = bTotal.average()
        val fpsAvg = bFps.average()
        val ramAvg = bRam.average()
        val pAvg = bProb.average()
        val pMin = bProb.minOrNull() ?: 0f
        val pMax = bProb.maxOrNull() ?: 0f
        val cosAvg = if (bCos.isNotEmpty()) bCos.average() else -1.0
        val verdict = if (pAvg >= EdgeAiEngine.DEEPFAKE_THRESH) "REAL" else "FAKE"

        // Guardar fila en CSV dentro de Android/data/com.example.edgeaifaceguard/files/benchmark_a54.csv
        val csvFile = File(getExternalFilesDir(null), "benchmark_a54.csv")
        val isNew = !csvFile.exists()
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        if (isNew) {
            csvFile.appendText("timestamp,run_id,frames,det_ms,df_ms,id_ms,total_ms,fps,ram_mb,p_real_mean,p_real_min,p_real_max,verdict,cos_mean\n")
        }
        csvFile.appendText(
            String.format(
                Locale.US,
                "%s,Run_%d,%d,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.4f,%.4f,%.4f,%s,%.4f\n",
                ts, benchCount, n, detAvg, dfAvg, idAvg, totalAvg, fpsAvg, ramAvg, pAvg, pMin, pMax, verdict, cosAvg
            )
        )

        val summary = String.format(
            Locale.US,
            "Run #%d (%d frames)\n\n" +
                    "FPS: %.1f | Total: %.1f ms\n" +
                    "Det: %.1f ms | DF: %.1f ms | ID: %.1f ms\n" +
                    "RAM: %.0f MB\n\n" +
                    "Deepfake: %s (p=%.3f [%.2f–%.2f])\n" +
                    "Identity cos: %s\n\n" +
                    "Saved to: %s",
            benchCount, n, fpsAvg, totalAvg, detAvg, dfAvg, idAvg, ramAvg,
            verdict, pAvg, pMin, pMax,
            if (cosAvg >= 0) String.format(Locale.US, "%.3f", cosAvg) else "N/A",
            csvFile.name
        )

        runOnUiThread {
            binding.btnBenchmark.isEnabled = true
            binding.btnBenchmark.text = "Benchmark (5s)"
            AlertDialog.Builder(this)
                .setTitle("Samsung Galaxy A54 Benchmark")
                .setMessage(summary)
                .setPositiveButton("OK", null)
                .show()
        }
    }

    private fun checkCameraPermissionAndStart() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val imageAnalysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        analyzeImageProxy(imageProxy)
                    }
                }

            val cameraSelector = CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis)
            } catch (e: Exception) {
                Toast.makeText(this, "Camera bind error: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeImageProxy(imageProxy: ImageProxy) {
        val localEngine = engine
        if (localEngine == null) {
            imageProxy.close()
            return
        }

        val rawBitmap = imageProxy.toBitmap()
        val rotation = imageProxy.imageInfo.rotationDegrees.toFloat()
        imageProxy.close()

        val matrix = Matrix().apply {
            if (rotation != 0f) postRotate(rotation)
            if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                postScale(-1f, 1f)
            }
        }
        val uprightBitmap = Bitmap.createBitmap(
            rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
        )
        if (uprightBitmap != rawBitmap) rawBitmap.recycle()

        val res = localEngine.processFrame(uprightBitmap)
        uprightBitmap.recycle()

        val fps = if (res.totalMs > 0f) 1000f / res.totalMs else 0f
        val ramMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory() +
                Debug.getNativeHeapAllocatedSize()) / (1024f * 1024f)

        // Acumular métricas si el Benchmark de 5s está activo
        var recTag = ""
        if (isBenchmarking) {
            val elapsed = System.currentTimeMillis() - benchStartMs
            val remSec = ((5000L - elapsed).coerceAtLeast(0L)) / 1000f
            recTag = String.format(Locale.US, " [REC %.1fs]", remSec)

            if (res.faceDetected && res.bufferCount == res.bufferCapacity) {
                bDet.add(res.detMs)
                bDf.add(res.dfMs)
                if (res.idMs > 0f) bId.add(res.idMs)
                bTotal.add(res.totalMs)
                bFps.add(fps)
                bRam.add(ramMb)
                bProb.add(res.avgProbReal)
                res.cosineSimilarity?.let { bCos.add(it) }
            }

            if (elapsed >= 5000L) {
                finishBenchmark()
            }
        }

        runOnUiThread {
            binding.overlayView.updateResult(res)
            binding.tvTelemetry.text = String.format(
                Locale.US,
                "FPS: %.1f | Total: %.1fms | Buf: %d/%d | RAM: %.0fMB%s\nDet: %.1fms | DF: %.1fms | ID: %.1fms",
                fps, res.totalMs, res.bufferCount, res.bufferCapacity, ramMb, recTag,
                res.detMs, res.dfMs, res.idMs
            )
            if (res.referenceJustCaptured) {
                Toast.makeText(this, "Reference face registered!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.execute { engine?.close() }
        cameraExecutor.shutdown()
    }
}