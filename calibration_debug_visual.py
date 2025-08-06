import cv2
import mediapipe as mp
import numpy as np
import time

# --- Konfigurasi ---
user_height_cm = 172
CAMERA_SOURCE = 0
POSE_HOLD_DURATION = 3.0

# --- Inisialisasi ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=2)
drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(CAMERA_SOURCE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Kalibrasi aktif. Posisi tubuh terlihat penuh. ESC untuk keluar.")

pose_valid_start = None
pose_captured = False

def draw_horizontal_guides(frame, color=(100, 100, 255)):
    h, w = frame.shape[:2]
    thirds = [int(h * f) for f in [0.1, 0.25, 0.5, 0.75, 0.9]]
    for y in thirds:
        cv2.line(frame, (0, y), (w, y), color, 1)
        cv2.putText(frame, f"{int((1 - y / h)*100)}%", (10, y - 5),
                    cv2.FONT_HERSHEY_PLAIN, 0.8, color, 1)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Kamera tidak tersedia.")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    annotated_frame = frame.copy()
    draw_horizontal_guides(annotated_frame)

    height_unit, scale_cm_per_unit = None, None

    if results.pose_landmarks:
        drawing.draw_landmarks(annotated_frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        lm = results.pose_landmarks.landmark

        try:
            top_y = lm[mp_pose.PoseLandmark.NOSE.value].y
            bottom_y = (lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y +
                        lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y) / 2

            height_unit = abs(top_y - bottom_y)
            if height_unit > 0:
                scale_cm_per_unit = user_height_cm / height_unit

            visibility = [lm[i].visibility for i in [mp_pose.PoseLandmark.NOSE.value,
                                                     mp_pose.PoseLandmark.LEFT_ANKLE.value,
                                                     mp_pose.PoseLandmark.RIGHT_ANKLE.value]]
            if all(v > 0.6 for v in visibility):
                if pose_valid_start is None:
                    pose_valid_start = time.time()
                elif time.time() - pose_valid_start >= POSE_HOLD_DURATION and not pose_captured:
                    print("\n=== HASIL KALIBRASI ===")
                    print(f"• Tinggi tubuh (unit MediaPipe): {height_unit:.4f}")
                    print(f"• Skala kamera: {scale_cm_per_unit:.2f} cm / unit")
                    print("=========================")
                    pose_captured = True
            else:
                pose_valid_start = None
                pose_captured = False
        except Exception as e:
            print("Gagal proses pose:", e)
            pose_valid_start = None

    else:
        pose_valid_start = None
        pose_captured = False

    # --- Tampilan Informasi ---
    h, w = annotated_frame.shape[:2]
    if height_unit and scale_cm_per_unit:
        if 170 <= scale_cm_per_unit <= 185:
            color = (0, 255, 0)
            label = "✅ Akurat"
        elif 160 <= scale_cm_per_unit <= 200:
            color = (0, 255, 255)
            label = "⚠️ Hampir akurat"
        else:
            color = (0, 0, 255)
            label = "❌ Tidak akurat"

        cv2.putText(annotated_frame, f"Unit Height: {height_unit:.4f}", (10, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(annotated_frame, f"Scale: {scale_cm_per_unit:.2f} cm/unit", (10, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(annotated_frame, label, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(annotated_frame, "Arahkan tubuh ke kamera...", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if pose_valid_start and not pose_captured:
        elapsed = time.time() - pose_valid_start
        cv2.putText(annotated_frame, f"Valid pose: {elapsed:.1f}s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Debug Kalibrasi Kamera", annotated_frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
