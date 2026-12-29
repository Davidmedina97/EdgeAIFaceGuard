# EdgeAIFaceGuard

**Real-time, fully offline deepfake detection and face verification on Android (Samsung Galaxy A54)**

![Platform](https://img.shields.io/badge/Platform-Android%20(Kotlin)-3DDC84?logo=android&logoColor=white)
![Runtime](https://img.shields.io/badge/Inference-LiteRT%201.4.2%20%7C%20TFLite%20FP16-FF6F00?logo=tensorflow&logoColor=white)
![Vision](https://img.shields.io/badge/Detection-MediaPipe%20BlazeFace-0097A7)
![Device](https://img.shields.io/badge/Galaxy%20A54%20CPU-18.1%20FPS%20%7C%20122%20MB%20RAM-1428A0)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

EdgeAIFaceGuard is an end-to-end mobile security system that simultaneously verifies **who** is in front of the camera and whether the face is **real or manipulated (Identity-Swap deepfake)** — entirely on-device with zero cloud inference. Developed as graduate coursework in Deep Learning and Pattern Recognition at Kocaeli University, it pairs a decoupled dual-branch neural architecture with a latent-space statistical audit.

<p align="center">
  <img src="assets/system_pipeline.jpeg" alt="EdgeAIFaceGuard System Pipeline" width="95%">
</p>

## Key Highlights

- **13.65 MB combined FP16 footprint:** `MobileNetV3Large Robust SBI` (**5.76 MB**) + `GhostFaceNet-V1` (**7.89 MB**) + MediaPipe `BlazeFace`.
- **18.1 ± 0.3 FPS on mid-range CPU:** Runs at **59.45 ± 0.95 ms/frame** using **122.0 ± 1.5 MB RAM** on a Samsung Galaxy A54 (Exynos 1380, ARM64 CPU, 4 threads).
- **5.47× fewer missed compressed deepfakes:** Retraining with 35% Self-Blended Images (SBI) and random compression cut missed degraded fake videos (`0.75×` downscale + JPEG `Q=45`) from **93/148 to 17/148** at zero extra runtime cost.
- **Unseen dataset generalization:** Improved detection on out-of-dataset Celeb-DF v2 face-swap videos from **1/3 to 3/3** with zero false alarms across live frontal webcam sessions.
- **Statistically audited decisions:** Latent-space testing (`Fisher J`, `Ledoit-Wolf Mahalanobis`, `PCA/LDA/SVM`, paired `McNemar`) confirmed both INT8 quantization collapse (`p = 1.30e-119`) and SBI robustness gains (`+412` net samples, `p = 2.16e-50`).

## Why a Decoupled Dual-Branch Design?

Face verification wants **invariance** to skin noise and lighting so an older reference photo still matches. Deepfake detection wants **sensitivity** to subtle pixel noise and blending boundaries. Sharing one backbone creates conflicting gradients (negative transfer). Decoupling both branches also saves CPU by running face verification every 5 frames and adds defense-in-depth via logical `AND` fusion (`REAL` **AND** `MATCH`).

| Branch | Crop & Input | Model (TFLite FP16) | Cadence | Threshold |
| :--- | :--- | :--- | :--- | :--- |
| **Forensic (Deepfake)** | Wide `1.3×` box, `224×224` RGB `[0, 255]` | `MobileNetV3Large Robust SBI` (5.76 MB) | Every frame (10-frame mean) | `p_real ≥ 0.3795` |
| **Biometric (Identity)** | Tight `1.05×` eye-aligned, `112×112` RGB `[-1, 1]` | `GhostFaceNet-V1` (7.89 MB) | Every 5 frames | `cos ≥ 0.2797` |

## Key Engineering Results

### 1. Why FP16 Beat INT8 Post-Training Quantization
On clean FaceForensics++ Identity-Swap video (`n = 295` videos, `2,839` frames), INT8 PTQ collapsed both selected models while saving only **5.80 MB** total (`7.85 MB` vs. `13.65 MB`):

| Model | FP16 Size | FP16 Clean Video | INT8 Size | INT8 PTQ Clean Video | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV3Large` (Base) | 5.76 MB | 0.9819 AUC / 95.59% Acc | 3.35 MB | 0.7715 AUC / 50.51% Acc | **Use FP16** |
| `EfficientNetV2B0` (Ref.) | 11.28 MB | 0.9817 AUC / 95.25% Acc | 6.82 MB | 0.9332 AUC / 77.97% Acc | INT8 fallback |
| `GhostFaceNet-V1` (ID) | 7.89 MB | 0.999996 cos vs. FP32 | 4.50 MB | 0.4716 cos vs. FP32 | **Use FP16** |

> **Hardware-aware rule:** Use `MobileNetV3Large FP16` on modern smartphones with FP16 support. Reserve `EfficientNetV2B0` for strict INT8-only edge hardware without Quantization-Aware Training (QAT).

### 2. Robustness to Social-Media Compression (Official TFLite FP16)
Models were evaluated on a deterministic degraded benchmark (`0.75×` downscale → upscale → JPEG `Q=45`) simulating messaging/social video compression:

| Model (TFLite FP16) | Test Set (Level) | Acc. | ROC-AUC | EER | Fake Recall | Fake F1 | Missed Fakes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`τ = 0.2945`) | Degraded (Video) | 68.14% | 0.8699 | 22.37% | 37.16% | 0.5392 | 93 / 148 |
| **Robust SBI (`τ = 0.3795`)** | **Clean (Video)** | **93.90%** | **0.9840** | **6.78%** | **93.24%** | **0.9388** | **10 / 148** |
| **Robust SBI (`τ = 0.3795`)** | **Degraded (Video)** | **87.46%** | **0.9478** | **12.20%** | **88.51%** | **0.8763** | **17 / 148** |

<p align="center">
  <img src="assets/fig5_cm_base_vs_robust_degraded (1).png" alt="Confusion matrices Base vs Robust SBI on degraded video" width="90%">
</p>

### 3. Pattern Recognition Latent-Space Audit (Phase 2, `n = 2,839` Frames)
Stripping the sigmoid head to inspect raw 960D/1,280D GAP embeddings confirmed why SBI works:

| Test Condition | Model | Fisher `J` | Mahalanobis `D_M` | LDA ROC-AUC | LDA EER | McNemar `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Degraded (`Q=45`) | Base | 0.91 | 4.59 | 0.8217 | 25.40% | — |
| Degraded (`Q=45`) | **Robust SBI** | **2.60 (2.84×)** | **5.40** | **0.9275** | **14.86% (−41.5%)** | **2.16×10⁻⁵⁰ (+412 net)** |
| Clean | Base vs. Robust | 7.67 vs. 6.34 | 8.30 vs. 7.80 | 0.9768 vs. 0.9758 | 6.55% vs. 7.19% | 0.482 (n.s.) |

### 4. On-Device Benchmark — Samsung Galaxy A54 (5s Automated Runs)

| Scenario | Mean `p_real` | DF Verdict | Mean `cos` | ID Verdict | Latency (FPS) | RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Genuine (Gallery Photo Ref.) | 0.9774 | REAL | 0.6684 | MATCH | 59.78 ms (18.0) | 120.7 |
| Genuine (Live Camera Ref.) | 0.9464 | REAL | 0.7969 | MATCH | 60.94 ms (17.5) | 120.3 |
| Real Impostor (Screen)* | 0.8661 | REAL | 0.2998* | NO MATCH* | 59.13 ms (18.2) | 122.5 |
| FF++ Deepfake (`001_870`) | **0.0905** | **FAKE** | 0.1586 | NO MATCH | 58.82 ms (18.2) | 122.6 |
| Celeb-DF v2 (`celeb_fake1`) | 0.7905 | REAL† | 0.2109 | NO MATCH | 58.58 ms (18.4) | 123.8 |
| **Core Mean ± Std (Runs 1–5)** | — | — | — | — | **59.45 ± 0.95 ms (18.1)** | **122.0 ± 1.5** |

<sub>*Includes initial camera movement; steady framing scored `cos = 0.10`. †Detected as `FAKE` in direct `.mp4` evaluation (`p_real = 0.2679`, on-device min `0.1742`); close-range LCD moiré raised the 5s mean. Two additional full-frame generative TikTok clips were outside the Identity-Swap training domain and were still blocked by the ID branch (`cos ≤ 0.2127`).</sub>

<p align="center">
  <img src="assets/fake.jpeg" alt="Samsung Galaxy A54 Live Demo" width="85%">
</p>
<p align="center">
  <img src="assets/real.jpeg" alt="Samsung Galaxy A54 Live Demo" width="85%">
</p>
<p align="center">
  <img src="assets/impostor.jpeg" alt="Samsung Galaxy A54 Live Demo" width="85%">
</p>

## Key Training & Mobile Implementation Choices

- **Artifact-preserving fine-tuning:** 3 frozen warm-up epochs → full unfreeze with `AdamW` (`wd = 1e-4`), `Dropout(0.4)`, `Label Smoothing (0.05)`, and **horizontal flip only** (skipping rotations/zooms that blur high-frequency `c23` traces).
- **Android stability fixes:** `MappedByteBuffer` asset loading (`noCompress += "tflite"`) to avoid MediaPipe path crashes, front-camera mirroring fix, pre-allocated reusable `ByteBuffer` tensors to avoid GC pauses, software `ImageDecoder` gallery enrollment, and a built-in 5s CSV benchmark logger.

## Repository Structure

- `notebooks/` — Training (Base & Robust SBI) and statistical PR audit notebooks.
- `desktop_prototype/` — Real-time OpenCV/TFLite webcam & video A/B evaluator + CSV logs.
- `android_app/` — Native Kotlin app (`CameraX`, `MediaPipe Tasks Vision`, `LiteRT 1.4.2`).
- `results/` — Official exported evaluation metrics (`CSV`/`JSON`).
- `docs/` — IEEE-format project report (6 pages).

## Getting Started

1. **Datasets:** Request access to [FaceForensics++](https://github.com/ondyari/FaceForensics) (`c23` Deepfakes + FaceSwap) and [LFW](http://vis-www.cs.umass.edu/lfw/). Raw/cropped datasets are excluded from this repository to respect dataset licenses.
2. **Pretrained TFLite models:** Download the FP16 `.tflite` bundle from the latest **GitHub Release** (`mobilenetv3large_robust_sbi_fp16.tflite`, `ghostfacenet_fp16.tflite`, `blaze_face_short_range.tflite`).
3. **Desktop prototype:**
   ```bash
   pip install -r requirements.txt
   python desktop_prototype/webcam_prototype.py
   ```
4. **Android app:** Place the three `.tflite` files into `android_app/app/src/main/assets/`, open `android_app/` in Android Studio, and deploy to an ARM64 Android device.

## Known Limitations & Roadmap

- **Full-frame diffusion videos:** Trained on Identity-Swap blending boundaries; future work targets multi-generator datasets (DF40/GenImage), CLIP/DINOv2 knowledge distillation, and SRM/DCT frequency branches.
- **Screen replay attacks (LCD moiré):** Adding a lightweight Presentation Attack Detection (PAD / liveness) front-end.
- **Strict subject-ID splitting & acceleration:** Enforce identity-grouped FF++ splits, evaluate Temporal Shift Modules (TSM), and benchmark LiteRT GPU/NPU delegates (>30 FPS).

## Citation & Author

**José David Medina Neira** — M.Sc. Student, Electronics & Communications Engineering, Kocaeli University
[LinkedIn](https://linkedin.com/in/davidmedina97) · [GitHub](https://github.com/Davidmedina97)
