import cv2
import mediapipe as mp
import numpy as np
import time

# --- Inisialisasi MediaPipe Pose ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=2)
drawing = mp.solutions.drawing_utils

# --- Input Tinggi Tubuh Nyata (cm) ---
user_height_cm = 172  # <--- ubah sesuai user

# --- Kamera: 0 untuk webcam lokal atau URL IP Camera ---
CAMERA_SOURCE = 0

# --- Konfigurasi Waktu Validasi Pose ---
POSE_HOLD_DURATION = 3.0  # detik

cap = cv2.VideoCapture(CAMERA_SOURCE)
print("Arahkan tubuh ke kamera. Kalibrasi otomatis setelah pose valid 3 detik...")

pose_valid_start = None
pose_captured = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Tidak bisa membaca kamera.")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    annotated_frame = frame.copy()
    if results.pose_landmarks:
        drawing.draw_landmarks(annotated_frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        lm = results.pose_landmarks.landmark
        visibility = [lm[i].visibility for i in [mp_pose.PoseLandmark.NOSE.value,
                                                 mp_pose.PoseLandmark.LEFT_ANKLE.value,
                                                 mp_pose.PoseLandmark.RIGHT_ANKLE.value]]
        # Cek apakah landmark utama cukup terlihat
        if all(v > 0.6 for v in visibility):
            if pose_valid_start is None:
                pose_valid_start = time.time()
            elif time.time() - pose_valid_start >= POSE_HOLD_DURATION and not pose_captured:
                try:
                    top_y = lm[mp_pose.PoseLandmark.NOSE.value].y
                    bottom_y = (lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y +
                                lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y) / 2
                    height_unit = abs(top_y - bottom_y)
                    scale_cm_per_unit = user_height_cm / height_unit if height_unit > 0 else None

                    print("\n=== HASIL KALIBRASI OTOMATIS ===")
                    print(f"• Tinggi tubuh (unit MediaPipe): {height_unit:.4f}")
                    print(f"• Skala kamera: {scale_cm_per_unit:.2f} cm / unit MediaPipe")
                    print("=================================")
                    pose_captured = True

                except Exception as e:
                    print("Gagal menghitung tinggi:", e)
        else:
            pose_valid_start = None
            pose_captured = False
    else:
        pose_valid_start = None
        pose_captured = False

    # Overlay informasi di tampilan kamera
    if pose_valid_start and not pose_captured:
        elapsed = time.time() - pose_valid_start
        cv2.putText(annotated_frame, f"Valid pose: {elapsed:.1f}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    elif not pose_valid_start:
        cv2.putText(annotated_frame, "Arahkan tubuh ke kamera...", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Kalibrasi Tinggi Otomatis", annotated_frame)

    if cv2.waitKey(1) == 27:  # ESC untuk keluar
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
