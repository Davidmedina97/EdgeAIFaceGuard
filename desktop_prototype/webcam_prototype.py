import os
import csv
import time
import argparse
import urllib.request
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

# ================= CONFIGURACIÓN POR DEFECTO =================
DEFAULT_DF_MODEL = "mobilenetv3large_robust_sbi_fp16.tflite"
DEFAULT_ID_MODEL = "ghostfacenet_fp16.tflite"
DETECTOR_MODEL_PATH = "detector.tflite"
REFERENCE_IMG_PATH = "referencia.jpg"
CSV_LOG_PATH = "pruebas_modelo_robusto.csv"

DEFAULT_DF_THRESH = 0.3795   # Umbral Youden calibrado del modelo robusto
IDENTITY_THRESH = 0.2797     # Umbral coseno calibrado en LFW
TEMPORAL_WINDOW = 10         # Buffer de Temporal Pooling
ID_EVERY_N_FRAMES = 5        # Frecuencia de verificación facial
LOG_DURATION_SEC = 5.0       # Ventana automática de registro en webcam
# =============================================================


def ensure_face_detector():
    if not os.path.exists(DETECTOR_MODEL_PATH):
        print("Descargando MediaPipe BlazeFace...")
        url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
        urllib.request.urlretrieve(url, DETECTOR_MODEL_PATH)


def get_crop(rgb_frame, bbox, scale=1.3):
    h_img, w_img, _ = rgb_frame.shape
    cx = bbox.origin_x + bbox.width // 2
    cy = bbox.origin_y + bbox.height // 2
    side = int(max(bbox.width, bbox.height) * scale)

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w_img, cx + side // 2)
    y2 = min(h_img, cy + side // 2)

    if x2 <= x1 or y2 <= y1:
        return None
    return rgb_frame[y1:y2, x1:x2]


def get_aligned_face_crop(rgb_frame, detection):
    crop = get_crop(rgb_frame, detection.bounding_box, scale=1.05)
    if crop is None or crop.size == 0:
        return None

    h_img, w_img, _ = rgb_frame.shape
    if detection.keypoints and len(detection.keypoints) >= 2:
        kp0, kp1 = detection.keypoints[0], detection.keypoints[1]
        p1 = (kp0.x * w_img, kp0.y * h_img)
        p2 = (kp1.x * w_img, kp1.y * h_img)
        if p1[0] > p2[0]:
            p1, p2 = p2, p1
        angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
        if abs(angle) < 40:
            ch, cw = crop.shape[:2]
            M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
            crop = cv2.warpAffine(crop, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop


def predict_deepfake(interp, in_idx, out_idx, rgb_crop_1_3x):
    resized = cv2.resize(rgb_crop_1_3x, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    interp.set_tensor(in_idx, np.expand_dims(resized, axis=0))
    interp.invoke()
    return float(interp.get_tensor(out_idx)[0][0])


def extract_identity_embedding(interp, in_idx, out_idx, rgb_crop_aligned):
    resized = cv2.resize(rgb_crop_aligned, (112, 112), interpolation=cv2.INTER_AREA).astype(np.float32)
    normalized = (resized - 127.5) * 0.0078125
    interp.set_tensor(in_idx, np.expand_dims(normalized, axis=0))
    interp.invoke()
    emb = interp.get_tensor(out_idx)[0]
    return emb / (np.linalg.norm(emb) + 1e-8)


def save_and_print_summary(records, test_name, model_name, df_thresh, source_label):
    if not records["p_real"]:
        print(f"⚠️ [{test_name}] No se capturaron fotogramas con rostro y buffer lleno.")
        return

    p_arr = np.array(records["p_real"], dtype=np.float32)
    df_ms_arr = np.array(records["df_ms"], dtype=np.float32)
    fps_arr = np.array(records["fps"], dtype=np.float32)
    id_ms_arr = np.array(records["id_ms"], dtype=np.float32) if records["id_ms"] else np.array([0.0])
    cos_arr = np.array(records["cos"], dtype=np.float32) if records["cos"] else None

    real_ratio = float(np.mean(p_arr >= df_thresh))
    p_mean, p_min, p_max = float(np.mean(p_arr)), float(np.min(p_arr)), float(np.max(p_arr))
    verdict = "REAL" if real_ratio >= 0.5 else "FAKE"
    stability = "Estable" if (real_ratio >= 0.95 or real_ratio <= 0.05) else f"Oscilante ({real_ratio*100:.0f}% REAL)"

    cos_mean = float(np.mean(cos_arr)) if cos_arr is not None else -1.0
    id_verdict = "N/A" if cos_arr is None else ("MATCH" if cos_mean >= IDENTITY_THRESH else "NO MATCH")

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_name": test_name,
        "model": os.path.basename(model_name),
        "threshold": df_thresh,
        "source": source_label,
        "frames": len(p_arr),
        "p_real_mean": round(p_mean, 4),
        "p_real_min": round(p_min, 4),
        "p_real_max": round(p_max, 4),
        "verdict": verdict,
        "stability": stability,
        "cos_mean": round(cos_mean, 4) if cos_arr is not None else "N/A",
        "id_verdict": id_verdict,
        "df_ms_mean": round(float(np.mean(df_ms_arr)), 2),
        "id_ms_mean": round(float(np.mean(id_ms_arr)), 2),
        "fps_mean": round(float(np.mean(fps_arr)), 1),
    }

    file_exists = os.path.exists(CSV_LOG_PATH)
    with open(CSV_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print("\n" + "=" * 78)
    print(f"📊 REGISTRO GUARDADO -> {test_name} ({row['model']} | thr={df_thresh})")
    print(f"   p_real: media={p_mean:.4f} | rango=[{p_min:.4f} – {p_max:.4f}] | n={len(p_arr)} frames")
    print(f"   Deepfake: {verdict} ({stability}) | ID: {id_verdict} (cos={row['cos_mean']})")
    print(f"   Edge: DF={row['df_ms_mean']} ms | ID={row['id_ms_mean']} ms | FPS={row['fps_mean']}")
    print(f"   Fila Markdown: | {test_name} | {p_min:.2f}–{p_max:.2f} (μ={p_mean:.2f}) | {verdict} ({stability}) | {row['df_ms_mean']} ms |")
    print("=" * 78 + "\n")


def new_record_bag():
    return {"p_real": [], "cos": [], "df_ms": [], "id_ms": [], "fps": []}


def main():
    parser = argparse.ArgumentParser(description="Prototipo Edge AI con registro automático de métricas.")
    parser.add_argument("--source", default="0", help="0 para webcam o ruta a un archivo .mp4")
    parser.add_argument("--name", default="Prueba_Webcam", help="Nombre del caso de prueba (ej. A1_Frontal)")
    parser.add_argument("--model", default=DEFAULT_DF_MODEL, help="Ruta del modelo TFLite de deepfake")
    parser.add_argument("--thresh", type=float, default=DEFAULT_DF_THRESH, help="Umbral p_real del modelo")
    parser.add_argument("--duration", type=float, default=LOG_DURATION_SEC, help="Duración en segundos al pulsar 'l'")
    args = parser.parse_args()

    ensure_face_detector()

    df_interp = Interpreter(model_path=args.model, num_threads=4)
    df_interp.allocate_tensors()
    df_in = df_interp.get_input_details()[0]["index"]
    df_out = df_interp.get_output_details()[0]["index"]

    id_interp = Interpreter(model_path=DEFAULT_ID_MODEL, num_threads=4)
    id_interp.allocate_tensors()
    id_in = id_interp.get_input_details()[0]["index"]
    id_out = id_interp.get_output_details()[0]["index"]

    base_opts = mp_python.BaseOptions(model_asset_path=DETECTOR_MODEL_PATH)
    options = vision.FaceDetectorOptions(base_options=base_opts, min_detection_confidence=0.6)
    detector = vision.FaceDetector.create_from_options(options)

    ref_embedding = None
    if os.path.exists(REFERENCE_IMG_PATH):
        ref_bgr = cv2.imread(REFERENCE_IMG_PATH)
        if ref_bgr is not None:
            ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=ref_rgb))
            if res.detections:
                best = max(res.detections, key=lambda d: d.categories[0].score)
                ref_crop = get_aligned_face_crop(ref_rgb, best)
                if ref_crop is not None:
                    ref_embedding = extract_identity_embedding(id_interp, id_in, id_out, ref_crop)
                    print(f"✅ Referencia cargada desde {REFERENCE_IMG_PATH}")

    is_webcam = args.source.isdigit()
    if is_webcam:
        cap_source = int(args.source)
    else:
        base_dir = r"C:\Users\Usuario\Desktop\Materias_Master\DeepLearning\Proyecto\App_Web"
        cap_source = args.source if os.path.isabs(args.source) else os.path.join(base_dir, args.source)

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente: {args.source}")

    prob_buffer = deque(maxlen=TEMPORAL_WINDOW)
    frame_count = 0
    last_sim = None
    last_id_ms = 0.0

    # En archivos de video, el registro inicia automáticamente; en webcam se activa con 'l'
    logging_active = not is_webcam
    log_start_time = None
    log_counter = 1
    records = new_record_bag()

    if is_webcam:
        print("Controles Webcam: [r] Registrar rostro | [l] Grabar ventana de 5s | [q] Salir")
    else:
        print(f"Evaluando archivo automáticamente: {args.source} (pulsa 'q' para cancelar)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_frame_start = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        df_ms = 0.0
        current_aligned = None
        avg_prob_real = None

        if results.detections:
            best_det = max(results.detections, key=lambda d: d.categories[0].score)
            bbox = best_det.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

            crop_df = get_crop(rgb, bbox, scale=1.3)
            if crop_df is not None:
                t0 = time.perf_counter()
                prob_real = predict_deepfake(df_interp, df_in, df_out, crop_df)
                df_ms = (time.perf_counter() - t0) * 1000.0
                prob_buffer.append(prob_real)

            avg_prob_real = float(np.mean(prob_buffer)) if prob_buffer else 0.5
            is_real = avg_prob_real >= args.thresh

            current_aligned = get_aligned_face_crop(rgb, best_det)
            if ref_embedding is not None and current_aligned is not None and (frame_count % ID_EVERY_N_FRAMES == 0):
                t0 = time.perf_counter()
                live_emb = extract_identity_embedding(id_interp, id_in, id_out, current_aligned)
                last_id_ms = (time.perf_counter() - t0) * 1000.0
                last_sim = float(np.dot(ref_embedding, live_emb))

            box_color = (0, 200, 0) if is_real else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(frame, f"{'REAL' if is_real else 'FAKE'} (p_real={avg_prob_real:.2f})",
                        (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

            if ref_embedding is None:
                id_text, id_color = "ID: Pulsa 'r' para registrar", (0, 215, 255)
            elif last_sim is not None:
                is_match = last_sim >= IDENTITY_THRESH
                id_text = f"ID: {'MATCH' if is_match else 'NO MATCH'} (cos={last_sim:.2f})"
                id_color = (0, 200, 0) if is_match else (0, 140, 255)
            else:
                id_text, id_color = "ID: Verificando...", (200, 200, 200)

            cv2.putText(frame, id_text, (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, id_color, 2)
        else:
            prob_buffer.clear()

        total_ms = (time.perf_counter() - t_frame_start) * 1000.0
        fps = 1000.0 / max(total_ms, 1.0)

        # Acumular métricas si el registro está activo y el buffer ya está lleno
        if logging_active and avg_prob_real is not None and len(prob_buffer) == TEMPORAL_WINDOW:
            records["p_real"].append(avg_prob_real)
            records["df_ms"].append(df_ms)
            records["fps"].append(fps)
            if last_sim is not None:
                records["cos"].append(last_sim)
            if last_id_ms > 0:
                records["id_ms"].append(last_id_ms)

        # Control de tiempo en modo webcam
        rec_banner = ""
        if is_webcam and logging_active:
            elapsed = time.perf_counter() - log_start_time
            remaining = max(0.0, args.duration - elapsed)
            rec_banner = f" | [REC {remaining:.1f}s]"
            if elapsed >= args.duration:
                label = f"{args.name}_{log_counter}"
                save_and_print_summary(records, label, args.model, args.thresh, "Webcam")
                logging_active = False
                records = new_record_bag()
                log_counter += 1

        hud = f"FPS: {fps:.1f} | DF: {df_ms:.1f}ms | ID: {last_id_ms:.1f}ms | Buf: {len(prob_buffer)}/{TEMPORAL_WINDOW}{rec_banner}"
        cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 255) if rec_banner else (255, 255, 255), 2)

        cv2.imshow("Edge AI: Deepfake + Face Verification", frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r") and current_aligned is not None:
            ref_embedding = extract_identity_embedding(id_interp, id_in, id_out, current_aligned)
            last_sim = 1.0
            print("✅ Rostro de referencia actualizado.")
        elif key == ord("l") and is_webcam and not logging_active:
            logging_active = True
            log_start_time = time.perf_counter()
            records = new_record_bag()
            print(f"🔴 Iniciando registro automático de {args.duration:.0f}s...")

    # Si era un video .mp4, guarda el resumen automáticamente al terminar el clip
    if not is_webcam:
        save_and_print_summary(records, args.name, args.model, args.thresh, os.path.basename(args.source))

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()