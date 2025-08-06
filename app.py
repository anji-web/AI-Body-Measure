# app.py - Main Flask application
from flask import Flask, render_template, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import os
from werkzeug.utils import secure_filename
from mediapipe.python.solutions.drawing_utils import draw_landmarks, DrawingSpec
import base64

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Utility functions
def distance(a, b):
    return np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)

def calculate_measurements(landmarks, user_height, user_weight):
    # Key landmarks
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    
    # Calculate scale factor
    pixel_height = abs(nose.y - left_ankle.y)
    scale = user_height / pixel_height
    
    # BMI adjustment
    bmi = user_weight / ((user_height / 100) ** 2)
    adjustment_factor = 1.08 if bmi > 27 else 0.95 if bmi < 18.5 else 1.0
    
    # Measurements
    shoulder_width = distance(left_shoulder, right_shoulder) * scale
    hip_width = distance(left_hip, right_hip) * scale
    
    measurements = {
        'chest': round(shoulder_width * 2.6 * adjustment_factor, 1),
        'waist': round(hip_width * 2.9 * adjustment_factor, 1),
        'hips': round(hip_width * 3.2 * adjustment_factor, 1),
        'shoulder_width': round(shoulder_width, 1),
        'arm_length': round((
            distance(left_shoulder, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]) +
            distance(landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value], 
                    landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value])
        ) * scale, 1),
        'neck': round(distance(
            landmarks[mp_pose.PoseLandmark.LEFT_EAR.value],
            landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value]
        ) * 2.5 * scale, 1)
    }
    
    return measurements

def validate_pose(landmarks):
    required_points = [
        mp_pose.PoseLandmark.NOSE,
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP,
        mp_pose.PoseLandmark.LEFT_ANKLE,
        mp_pose.PoseLandmark.RIGHT_ANKLE
    ]
    
    # Check if all required points are visible
    for point in required_points:
        if not landmarks[point.value].visibility > 0.5:
            return False, "Please ensure all body parts are visible"
    
    # Check alignment
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    
    shoulder_level_diff = abs(left_shoulder.y - right_shoulder.y)
    hip_level_diff = abs(left_hip.y - right_hip.y)
    
    if shoulder_level_diff > 0.03 or hip_level_diff > 0.03:
        return False, "Please stand straight with shoulders level"
    
    return True, "Good pose!"

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/measure', methods=['POST'])
def measure():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        image = cv2.imread(filepath)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            return jsonify({'error': 'No pose detected'}), 400

        landmarks = results.pose_landmarks.landmark
        user_height = float(request.form.get('height', 170))
        user_weight = float(request.form.get('weight', 70))

        is_valid, message = validate_pose(landmarks)

        # Warnai landmark
        color = (0, 255, 0) if is_valid else (0, 0, 255)  # Green if valid, red if not
        draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=DrawingSpec(color=color, thickness=2, circle_radius=3),
            connection_drawing_spec=DrawingSpec(color=color, thickness=2)
        )

        # Encode image to base64
        _, buffer = cv2.imencode('.jpg', image)
        encoded_image = base64.b64encode(buffer).decode('utf-8')
        preview_data_uri = f"data:image/jpeg;base64,{encoded_image}"

        if not is_valid:
            return jsonify({
                'error': message,
                'preview': preview_data_uri
            }), 400

        measurements = calculate_measurements(landmarks, user_height, user_weight)

        return jsonify({
            'status': 'success',
            'measurements': measurements,
            'message': message,
            'preview': preview_data_uri
        })

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)