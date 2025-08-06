import sys
import cv2
import mediapipe as mp
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QLineEdit, QMessageBox, QGroupBox, QGridLayout, QInputDialog
)
from PyQt5.QtGui import QPixmap, QImage, QDoubleValidator
from PyQt5.QtCore import Qt, QTimer, QDateTime, QUrl
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent

# Inisialisasi MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2, # Pastikan ini 2 untuk akurasi dan fitur 3D terbaik
    smooth_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
drawing = mp.solutions.drawing_utils
DrawingSpec = drawing.DrawingSpec

# --- PERUBAHAN UTAMA DI SINI: distance_3d SEKARANG MURNI 2D ---
def distance_3d(a, b, scale_factor): # Tetap namakan 3d untuk kompatibilitas, tapi hanya pakai x,y
    """Calculate 2D Euclidean distance between two landmarks given a scale factor, ignoring Z."""
    return np.sqrt(
        ((a.x - b.x) * scale_factor)**2 +
        ((a.y - b.y) * scale_factor)**2
        # Z-coordinate diabaikan
    )

def distance_2d(a, b, scale_factor):
    """Calculate 2D Euclidean distance (in cm) between two landmarks."""
    return np.sqrt(
        ((a.x - b.x) * scale_factor)**2 +
        ((a.y - b.y) * scale_factor)**2
    )

def calculate_angle(a, b, c):
    """Calculate the angle between three points (using 3D coordinates if available)"""
    # Untuk perhitungan sudut, kita bisa tetap pakai 3D jika ada, karena sudut relatif lebih stabil
    # Namun jika Anda ingin sepenuhnya 2D, hapus bagian 'z'
    if hasattr(a, 'z') and hasattr(b, 'z') and hasattr(c, 'z'):
        ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
        bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    else: # Ini akan selalu dipanggil jika kita hanya mengandalkan x, y
        ba = np.array([a.x - b.x, a.y - b.y])
        bc = np.array([c.x - b.x, c.y - b.y])
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    
    return angle

def calculate_body_ratios(landmarks):
    """
    Calculate body proportions for validation (using 2D distances for normalized ratios).
    We use a dummy scale_factor of 1.0 because these are ratios of normalized units.
    """
    lm = lambda x: landmarks[mp_pose.PoseLandmark[x].value]
    
    shoulder_to_hip_L = distance_2d(lm('LEFT_SHOULDER'), lm('LEFT_HIP'), 1.0)
    shoulder_to_hip_R = distance_2d(lm('RIGHT_SHOULDER'), lm('RIGHT_HIP'), 1.0)
    hip_to_knee_L = distance_2d(lm('LEFT_HIP'), lm('LEFT_KNEE'), 1.0)
    hip_to_knee_R = distance_2d(lm('RIGHT_HIP'), lm('RIGHT_KNEE'), 1.0)
    knee_to_ankle_L = distance_2d(lm('LEFT_KNEE'), lm('LEFT_ANKLE'), 1.0)
    knee_to_ankle_R = distance_2d(lm('RIGHT_KNEE'), lm('RIGHT_ANKLE'), 1.0)

    torso_length = (shoulder_to_hip_L + shoulder_to_hip_R) / 2
    leg_length = (hip_to_knee_L + knee_to_ankle_L + hip_to_knee_R + knee_to_ankle_R) / 2

    shoulder_width = distance_2d(lm('LEFT_SHOULDER'), lm('RIGHT_SHOULDER'), 1.0)
    hip_width = distance_2d(lm('LEFT_HIP'), lm('RIGHT_HIP'), 1.0)

    return {
        'torso_leg_ratio': torso_length / leg_length if leg_length > 0 else 0,
        'shoulder_hip_ratio': shoulder_width / hip_width if hip_width > 0 else 0,
        'arm_torso_ratio': distance_2d(lm('LEFT_SHOULDER'), lm('LEFT_ELBOW'), 1.0) / torso_length if torso_length > 0 else 0
    }

def calculate_measurements(landmarks, user_height_cm, user_weight_kg, scale_factor_pixel_to_cm=None):
    """
    Enhanced measurement calculation using 2D landmarks (x, y) from MediaPipe.
    """
    lm = lambda x: landmarks[mp_pose.PoseLandmark[x].value]

    # --- REVISI KALIBRASI SKALA MENJADI MURNI 2D ---
    # Gunakan Y-coordinate untuk tinggi vertikal (lebih stabil dari Z untuk skala)
    
    # Ambil titik tertinggi yang stabil (misal NOSE atau rata-rata EYE/EAR)
    top_body_y = lm('NOSE').y 
    # top_body_y = (lm('LEFT_EYE').y + lm('RIGHT_EYE').y) / 2 # Alternatif jika hidung tidak stabil

    # Ambil titik terendah yang stabil (rata-rata ANKLE atau HEEL)
    bottom_body_y = (lm('LEFT_ANKLE').y + lm('RIGHT_ANKLE').y) / 2
    # bottom_body_y = (lm('LEFT_HEEL').y + lm('RIGHT_HEEL').y) / 2 # Alternatif jika ANKLE tidak stabil

    # Tinggi dalam unit MediaPipe (normalized y-coordinate, 0.0-1.0)
    total_pixel_height_mp_unit = abs(top_body_y - bottom_body_y) 

    scale = None
    if scale_factor_pixel_to_cm is None:
        if total_pixel_height_mp_unit > 0:
            scale = user_height_cm / total_pixel_height_mp_unit
            # PERHATIKAN AMBANG BATAS SKALA INI! Sesuaikan dengan pengalaman Anda
            # Rentang ini sangat bergantung pada resolusi kamera dan jarak subjek
            # Misalnya, untuk 720p pada jarak 1.5-2.5m, skala bisa sekitar 150-300 cm/unit MP.
            if not (100 < scale < 350): # Diperluas sedikit untuk fleksibilitas
                 print(f"Warning: Skala awal {scale:.2f} terlihat tidak wajar (diluar 100-350 cm/unit MP). Periksa pose/input.")
                 scale = None 
        else:
            print("Warning: Tinggi piksel nol, tidak dapat menghitung skala.")
    else:
        scale = scale_factor_pixel_to_cm
        print(f"Menggunakan skala terkalibrasi: {scale:.2f} cm/unit MP")

    if scale is None:
        return None, None

    bmi = user_weight_kg / ((user_height_cm / 100)**2)
    # Menonaktifkan penyesuaian BMI untuk debugging awal, atau sesuaikan faktor
    chest_adj, waist_adj, hip_adj, arm_adj, thigh_adj, neck_adj, calf_adj = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 

    # Jika Anda ingin tetap menggunakan penyesuaian BMI, pastikan angkanya valid
    # Contoh faktor penyesuaian yang mungkin lebih realistis (masih perlu validasi empiris)
    if bmi > 28:
        chest_adj = 1.15
        waist_adj = 1.20
        hip_adj = 1.15
        arm_adj = 1.10
        thigh_adj = 1.15
        neck_adj = 1.10
        calf_adj = 1.15
    elif bmi > 23:
        chest_adj = 1.08
        waist_adj = 1.12
        hip_adj = 1.08
        arm_adj = 1.05
        thigh_adj = 1.08
        neck_adj = 1.05
        calf_adj = 1.08
    elif bmi < 18.5:
        chest_adj = 0.90
        waist_adj = 0.88
        hip_adj = 0.90
        arm_adj = 0.92
        thigh_adj = 0.90
        neck_adj = 0.92
        calf_adj = 0.90
        
    
    # Virtual horizontal line pada posisi puting (offset dari bahu)
    # Ambil Y dari shoulder
    shoulder_y = (lm('LEFT_SHOULDER').y + lm('RIGHT_SHOULDER').y) / 2
    PUTING_OFFSET_CM = 22
    puting_offset_y = PUTING_OFFSET_CM / user_height_cm
    puting_y = shoulder_y + puting_offset_y

    # Virtual horizontal line pada posisi dada lebar (20cm turun dari bahu)
    LEBAR_DADA_OFFSET_CM = 20
    lebar_dada_offset_y = LEBAR_DADA_OFFSET_CM / user_height_cm
    lebar_dada_y = shoulder_y + lebar_dada_offset_y

    # Lebar Bahu (menggunakan jarak 2D)
    shoulder_width_2d = distance_2d(lm('LEFT_SHOULDER'), lm('RIGHT_SHOULDER'), scale)
    
    # Estimasi lebar dada di garis puting
    chest_width = estimate_horizontal_width_at_y(landmarks, puting_y, scale)
    
    # Lingkar Dada (Pendekatan 2D: hanya dari lebar horizontal dengan faktor empiris)
    # Ini sangat perkiraan. Mungkin perlu dikalikan dengan PI jika menganggapnya elips sempurna.
    # Faktor 1.2-1.5 adalah perkiraan lingkar berdasarkan lebar.
    chest_circumference = chest_width * np.pi * chest_adj if chest_width else shoulder_width_2d * 1.35 * chest_adj

    # Lingkar Perut/Pinggang (Pendekatan 2D)
    # Menggunakan jarak antara LEFT_HIP dan RIGHT_HIP sebagai proxy untuk lebar pinggang
    waist_width_horizontal = distance_2d(lm('LEFT_HIP'), lm('RIGHT_HIP'), scale) * 0.8 # Mengurangi sedikit dari hip width
    waist_circumference = waist_width_horizontal * 1.25 * waist_adj # <--- Sesuaikan faktor ini (misal 1.25)

    # Lingkar Pinggul (Pendekatan 2D)
    hip_width_horizontal = distance_2d(lm('LEFT_HIP'), lm('RIGHT_HIP'), scale)
    hip_circumference = hip_width_horizontal * 1.3 * hip_adj # <--- Sesuaikan faktor ini (misal 1.3)
    
    # Panjang Lengan (menggunakan jarak 2D)
    upper_arm_length = distance_2d(lm('LEFT_SHOULDER'), lm('LEFT_ELBOW'), scale)
    lower_arm_length = distance_2d(lm('LEFT_ELBOW'), lm('LEFT_WRIST'), scale)
    
    # Lingkar Lengan (Pendekatan 2D: dari panjang lengan dengan faktor empiris)
    arm_circumference = upper_arm_length * 0.45 * arm_adj # <--- Sesuaikan faktor ini (misal 0.45)
    
    # Lingkar Leher (Pendekatan 2D: menggunakan jarak EAR)
    neck_circumference = distance_2d(lm('LEFT_EAR'), lm('RIGHT_EAR'), scale) * 1.3 * neck_adj # <--- Sesuaikan faktor ini
    
    # Lingkar Paha (menggunakan jarak 2D antara pinggul-lutut)
    thigh_length_2d = distance_2d(lm('LEFT_HIP'), lm('LEFT_KNEE'), scale)
    thigh_circumference = thigh_length_2d * 0.7 * thigh_adj # <--- Sesuaikan faktor ini (misal 0.7)
    
    # Lingkar Betis (menggunakan jarak 2D antara lutut-pergelangan kaki)
    calf_length_2d = distance_2d(lm('LEFT_KNEE'), lm('LEFT_ANKLE'), scale)
    calf_circumference = calf_length_2d * 0.6 * calf_adj # <--- Sesuaikan faktor ini (misal 0.6)

    # --- PENAMBAHAN/PENYESUAIAN SESUAI FORM UKUR WHB FIX.PDF ---
    
    # [cite_start]1. Panjang Badan: "Diukur dari depan pundak samping leher sampai pangkal jempol, selangkangan". [cite: 42]
    # Menggunakan tinggi total dari hidung ke rata-rata pergelangan kaki sebagai proxy.
    panjang_badan = abs(lm('NOSE').y - (lm('LEFT_ANKLE').y + lm('RIGHT_ANKLE').y) / 2) * scale 
    
    lebar_dada_value = estimate_horizontal_width_at_y(landmarks, lebar_dada_y, scale)

    # [cite_start]5. Lebar Dada: "Turun dari pundak 20cm atau pertengahan dada dekat pinggir ketiak" [cite: 56]
    # Menggunakan lebar bahu sebagai basis, diasumsikan dada lebih sempit sedikit di bawah bahu
    lebar_dada = lebar_dada_value if lebar_dada_value else shoulder_width_2d * 0.9

    # [cite_start]6. Lebar Bahu Full: "Diukur dari tulang bahu, lebihkan 1cm kanan dan kirinya, melengkung mengikuti tubuh" [cite: 63]
    # Ini sudah dihitung sebagai shoulder_width_2d
    lebar_bahu_full = shoulder_width_2d

    # [cite_start]7. Punggung: "Diukur dari ketiak kiri hingga ketiak kanan, dilihat apabila melengkung" [cite: 63]
    # Mirip dengan Lebar Bahu Full, bisa diasumsikan sama atau sedikit berbeda
    punggung = shoulder_width_2d * 1.0 # Faktor 1.0 atau sedikit lebih besar jika punggung lebih lebar

    # [cite_start]8. Lebar Pundak: "Diukur dari ujung leher ke ujung bahu" [cite: 68]
    # Ini adalah lebar dari tengah leher ke satu bahu. Menggunakan rata-rata dari kedua sisi.
    lebar_pundak = ((distance_2d(lm('NOSE'), lm('LEFT_SHOULDER'), scale) + distance_2d(lm('NOSE'), lm('RIGHT_SHOULDER'), scale)) / 2) * 0.5 
    # A more direct approximation for "ujung leher ke ujung bahu" might be a fraction of the full shoulder width:
    # lebar_pundak = shoulder_width_2d / 2 * 0.7 # Faktor ini perlu diuji

    # [cite_start]9. Panjang Tangan: "Diukur dari ujung bahu tangan sampai ke mata tangan dan lebihkan 2cm/ PJG PENDEK" [cite: 72]
    panjang_tangan = upper_arm_length + lower_arm_length + 2.0 # Tambah 2cm

    # [cite_start]10. Bisep: "Diukur tegak lurus terhadap tangan di area ketiak" [cite: 76]
    # Menggunakan arm_circumference yang sudah ada
    lingkar_bisep = arm_circumference

    # [cite_start]13. Panjang Celana: "Diukur dari pusar turun +/- 2cm sampai ke mata kaki" [cite: 96]
    # Menggunakan panjang kaki dari pinggul ke pergelangan kaki sebagai proxy.
    panjang_celana = distance_2d(lm('LEFT_HIP'), lm('LEFT_ANKLE'), scale) # Ini sama dengan total_leg_length sebelumnya

    # [cite_start]15. Pesak: "Diukur dari titik lingkar pinggang tengah sampai dengan sejajar titik pertama" [cite: 103]
    # Sangat sulit diukur akurat dengan MediaPipe 2D. Akan ditandai sebagai tidak tersedia.
    pesak = "Tidak dapat diukur akurat secara otomatis"

    # [cite_start]12. Krong: "Diukur dari ujung ketiak ke ujung bahu luar (melingkar)" [cite: 83]
    # Sangat sulit diukur akurat dengan MediaPipe 2D. Akan ditandai sebagai tidak tersedia.
    krong = "Tidak dapat diukur akurat secara otomatis"


    measurements = {
        'Panjang Badan': round(panjang_badan, 1),
        'Lingkar Dada': round(chest_circumference, 1),
        'Lingkar Perut': round(waist_circumference, 1), # Sesuai definisi pusar/terlebar perut [cite: 56]
        'Lingkar Pinggul': round(hip_circumference, 1),
        'Lebar Dada': round(lebar_dada, 1),
        'Lebar Bahu Full': round(lebar_bahu_full, 1),
        'Punggung': round(punggung, 1),
        'Lebar Pundak': round(lebar_pundak, 1),
        'Panjang Tangan': round(panjang_tangan, 1),
        'Lingkar Bisep': round(lingkar_bisep, 1),
        'Lingkar Leher': round(neck_circumference, 1),
        'Krong': krong, # Not measurable
        'Panjang Celana': round(panjang_celana, 1),
        'Lingkar Pinggang': round(waist_circumference, 1), # Menggunakan nilai yang sama dengan Lingkar Perut sesuai overlap definisi di form [cite: 96]
        'Pesak': pesak, # Not measurable
        'Lingkar Paha': round(thigh_circumference, 1),
        'Lingkar Betis': round(calf_circumference, 1),
    }
    
    return measurements, scale

def estimate_horizontal_width_at_y(landmarks, target_y, scale):
    """Ambil titik paling kiri dan kanan pada target_y dengan toleransi"""
    candidates = []
    for lm in landmarks:
        if abs(lm.y - target_y) < 0.01:  # toleransi sempit
            candidates.append(lm.x)
    if candidates:
        width = (max(candidates) - min(candidates)) * scale
        return width
    else:
        return None  # Tidak ada titik di posisi ini

def validate_pose(landmarks):
    """Enhanced pose validation with more checks and specific feedback"""
    lm = lambda x: landmarks[mp_pose.PoseLandmark[x].value]

    required_landmarks = [
        'NOSE', 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_HIP', 'RIGHT_HIP',
        'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE',
        'LEFT_ELBOW', 'RIGHT_ELBOW', 'LEFT_WRIST', 'RIGHT_WRIST',
        'LEFT_EAR', 'RIGHT_EAR' # Tambahkan telinga untuk pengukuran leher
    ]
    
    for name in required_landmarks:
        if lm(name).visibility < 0.5:
            return False, f"Pastikan '{name.replace('_', ' ').title()}' terlihat jelas (visibilitas rendah)."

    shoulder_diff = abs(lm('LEFT_SHOULDER').y - lm('RIGHT_SHOULDER').y)
    hip_diff = abs(lm('LEFT_HIP').y - lm('RIGHT_HIP').y)
    
    if shoulder_diff > 0.05 or hip_diff > 0.05:
        return False, "Berdiri tegak. Pastikan bahu dan pinggul sejajar."

    # Lengan lurus bisa jadi lebih ketat atau longgar tergantung kebutuhan
    left_elbow_angle = calculate_angle(lm('LEFT_SHOULDER'), lm('LEFT_ELBOW'), lm('LEFT_WRIST'))
    right_elbow_angle = calculate_angle(lm('RIGHT_SHOULDER'), lm('RIGHT_ELBOW'), lm('RIGHT_WRIST'))
    
    if left_elbow_angle < 125 or right_elbow_angle < 125: # Disesuaikan agar tidak terlalu ketat
        return False, "Rentangkan kedua lengan lurus ke bawah, menempel di sisi tubuh."

    knee_dist_horizontal = distance_3d(lm('LEFT_KNEE'), lm('RIGHT_KNEE'), 1.0) # Menggunakan distance_3d baru (efektif 2D)
    ankle_dist_horizontal = distance_3d(lm('LEFT_ANKLE'), lm('RIGHT_ANKLE'), 1.0) # Menggunakan distance_3d baru (efektif 2D)
    shoulder_width_norm = distance_3d(lm('LEFT_SHOULDER'), lm('RIGHT_SHOULDER'), 1.0) # Menggunakan distance_3d baru (efektif 2D)

    if shoulder_width_norm > 0 and (knee_dist_horizontal > shoulder_width_norm * 0.6 or ankle_dist_horizontal > shoulder_width_norm * 0.6):
        return False, "Berdiri dengan kaki selebar bahu, tidak terlalu lebar."
    
    if lm('LEFT_ANKLE').y < lm('LEFT_KNEE').y - 0.01 or lm('RIGHT_ANKLE').y < lm('RIGHT_KNEE').y - 0.01: # Tambah toleransi untuk kedua sisi
        return False, "Luruskan kaki, jangan menekuk lutut."

    # Z-diff untuk kemiringan frontal juga diabaikan untuk konsistensi 2D
    # Ini sengaja dikomentari untuk pendekatan murni 2D
    # shoulder_z_diff = abs(lm('LEFT_SHOULDER').z - lm('RIGHT_SHOULDER').z)
    # hip_z_diff = abs(lm('LEFT_HIP').z - lm('RIGHT_HIP').z)
    
    # if shoulder_z_diff > 0.15 or hip_z_diff > 0.15: # Nonaktifkan atau sesuaikan jika Anda ingin sepenuhnya 2D
    #     return False, "Berdiri menghadap kamera secara lurus. Jangan miring."
    
    return True, "Pose valid dan siap diukur!"

class BodyMeasureWebcam(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aplikasi Pengukur Tubuh Presisi Tinggi (2D)") # Judul disesuaikan
        self.capture = None 
        self.setup_ui() 
        self.setup_camera_source() 
        self.setup_timer()
        
        self.measurement_history = []
        self.calibration_frames = []
        self.calibrated_scale_factor = None

        self.player = QMediaPlayer()
        
    def setup_camera_source(self):
        # Dialog untuk memilih sumber kamera
        camera_options = ["Kamera Laptop (Default)", "Kamera HP (IP Webcam URL)"]
        item, ok = QInputDialog.getItem(self, "Pilih Sumber Kamera", "Pilih sumber kamera:", camera_options, 0, False)
        
        if ok and item:
            if item == "Kamera Laptop (Default)":
                self.setup_camera(0) # Index default untuk webcam laptop
            elif item == "Kamera HP (IP Webcam URL)":
                url_text, url_ok = QInputDialog.getText(self, "Masukkan URL IP Webcam", 
                                                         "Masukkan URL dari aplikasi IP Webcam di HP Anda (misal: http://192.168.1.100:8080/video):")
                if url_ok and url_text:
                    self.setup_camera(url_text.strip())
                else:
                    QMessageBox.critical(self, "Error Kamera", "URL IP Webcam tidak valid. Menggunakan kamera laptop sebagai fallback.")
                    self.setup_camera(0)
        else:
            QMessageBox.critical(self, "Error Kamera", "Tidak ada sumber kamera yang dipilih. Menggunakan kamera laptop sebagai fallback.")
            self.setup_camera(0) # Default ke kamera laptop jika user membatalkan

    def setup_camera(self, source):
        self.capture = cv2.VideoCapture(source)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        
        if not self.capture.isOpened():
            QMessageBox.critical(self, "Error Kamera", f"Tidak dapat mengakses kamera ({source}). Pastikan kamera terhubung/URL benar dan tidak digunakan oleh aplikasi lain.")
            sys.exit(1)
        
    def setup_ui(self):
        main_layout = QVBoxLayout()
        
        input_group = QGroupBox("Informasi Pengguna")
        input_layout = QGridLayout()
        
        self.height_input = QLineEdit()
        self.height_input.setPlaceholderText("Tinggi Badan (cm)")
        self.height_input.setText("172.5")
        self.height_input.setValidator(QDoubleValidator(100.0, 250.0, 1, self))
        
        self.weight_input = QLineEdit()
        self.weight_input.setPlaceholderText("Berat Badan (kg)")
        self.weight_input.setText("72.0")
        self.weight_input.setValidator(QDoubleValidator(30.0, 200.0, 1, self))
        
        input_layout.addWidget(QLabel("Tinggi Badan (cm):"), 0, 0)
        input_layout.addWidget(self.height_input, 0, 1)
        input_layout.addWidget(QLabel("Berat Badan (kg):"), 1, 0)
        input_layout.addWidget(self.weight_input, 1, 1)
        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)

        btn_layout = QHBoxLayout()
        
        self.capture_btn = QPushButton("Ambil Pengukuran Manual")
        self.capture_btn.clicked.connect(self.capture_measurement)
        self.capture_btn.setMinimumHeight(40)
        
        self.calibrate_btn = QPushButton("Mulai Kalibrasi Kamera")
        self.calibrate_btn.clicked.connect(self.start_calibration)
        self.calibrate_btn.setMinimumHeight(40)
        
        self.auto_capture_btn = QPushButton("Aktifkan Mode Otomatis")
        self.auto_capture_btn.clicked.connect(self.toggle_auto_capture)
        self.auto_capture_btn.setCheckable(True)
        self.auto_capture_btn.setMinimumHeight(40)

        btn_layout.addWidget(self.calibrate_btn)
        btn_layout.addWidget(self.capture_btn)
        btn_layout.addWidget(self.auto_capture_btn)
        main_layout.addLayout(btn_layout)
        
        self.status_label = QLabel("Selamat datang! Masukkan tinggi & berat Anda.")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14pt; color: #333; padding: 10px; border: 1px solid #ccc; border-radius: 5px;")
        
        self.img_label = QLabel("Memuat kamera...")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(640, 480)
        self.img_label.setStyleSheet("border: 2px solid #ddd; background-color: black;")
        
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(self.img_label)

        self.results_label = QLabel("Hasil Pengukuran Akan Muncul Di Sini.")
        self.results_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.results_label.setStyleSheet("font-size: 12pt; padding: 10px; border: 1px solid #eee; background-color: #f9f9f9;")
        self.results_label.setWordWrap(True)
        main_layout.addWidget(self.results_label)
        
        self.setLayout(main_layout)
        
    def setup_timer(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        
        self.valid_pose_start = None
        self.auto_capture = False
        self.calibrating = False
        self.countdown_start_time = None
        self.countdown_seconds = 3
        
    def update_frame(self):
        if self.capture is None:
            self.status_label.setText("Kamera belum siap. Silakan pilih sumber kamera.")
            return

        ret, frame = self.capture.read()
        if not ret:
            self.status_label.setText("Error: Tidak dapat membaca kamera. Periksa koneksi atau URL IP Webcam.")
            return
            
        frame = cv2.flip(frame, 1)
        self.frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = pose.process(rgb)
        
        current_status_message = "Siap mengukur. Pastikan Anda berada di depan kamera."
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            valid_pose, msg = validate_pose(landmarks)
            
            color = (0, 255, 0) if valid_pose else (0, 0, 255)
            drawing.draw_landmarks(
                rgb, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                DrawingSpec(color=color, thickness=3, circle_radius=4),
                DrawingSpec(color=color, thickness=3)
            )
            
            current_status_message = msg
            
            if self.auto_capture:
                self.handle_auto_capture_logic(valid_pose, msg, frame, results)
            elif self.calibrating:
                self.handle_calibration_logic(valid_pose, msg, frame, results)

        else:
            current_status_message = "Tidak ada postur terdeteksi. Pastikan Anda terlihat penuh di kamera."
            if self.auto_capture or self.calibrating:
                self.valid_pose_start = None
                self.countdown_start_time = None

        self.status_label.setText(current_status_message)
        self.display_image(rgb)
        
    def handle_auto_capture_logic(self, valid_pose, msg, frame, results):
        now = QDateTime.currentDateTime()
        
        if valid_pose:
            if self.valid_pose_start is None:
                self.valid_pose_start = now
                self.countdown_start_time = now
                self.status_label.setText(f"Pose valid terdeteksi! Tahan {self.countdown_seconds} detik...")
            
            elapsed_seconds = self.countdown_start_time.secsTo(now)
            if elapsed_seconds < self.countdown_seconds:
                remaining_time = self.countdown_seconds - elapsed_seconds
                self.status_label.setText(f"Pose valid terdeteksi! Tahan {remaining_time} detik...")
            else:
                try:
                    height = float(self.height_input.text())
                    weight = float(self.weight_input.text())
                    
                    if len(self.measurement_history) < 10:
                        self.measurement_history.append((results.pose_landmarks.landmark, height, weight))
                        self.status_label.setText(f"Mengumpulkan data untuk akurasi optimal... ({len(self.measurement_history)}/10)")
                        return
                    
                    avg_measurements = self.average_measurements_from_history()
                    if avg_measurements:
                        self.show_results(avg_measurements, frame, results)
                        self.valid_pose_start = None
                        self.measurement_history = []
                        self.play_sound("success.wav")
                        self.toggle_auto_capture()
                except ValueError:
                    self.status_label.setText("Error: Masukkan tinggi/berat valid.")
                except Exception as e:
                    self.status_label.setText(f"Error pengukuran: {e}")
        else:
            self.valid_pose_start = None
            self.countdown_start_time = None
            self.measurement_history = []
            self.status_label.setText(f"Mode Otomatis Aktif: {msg}")

    def handle_calibration_logic(self, valid_pose, msg, frame, results):
        now = QDateTime.currentDateTime()

        if valid_pose:
            if self.countdown_start_time is None:
                self.countdown_start_time = now
                self.status_label.setText(f"Kalibrasi: Pose valid terdeteksi! Tahan {self.countdown_seconds} detik.")

            elapsed_seconds = self.countdown_start_time.secsTo(now)
            if elapsed_seconds < self.countdown_seconds:
                remaining_time = self.countdown_seconds - elapsed_seconds
                self.status_label.setText(f"Kalibrasi: Pose valid terdeteksi! Tahan {remaining_time} detik.")
            else:
                if len(self.calibration_frames) < 30:
                    self.calibration_frames.append((frame, results.pose_landmarks.landmark))
                    self.status_label.setText(f"Kalibrasi: Mengumpulkan data... ({len(self.calibration_frames)}/30)")
                else:
                    self.finish_calibration()
        else:
            self.countdown_start_time = None
            self.calibration_frames = []
            self.status_label.setText(f"Kalibrasi: {msg}")
            
    def capture_measurement(self):
        if self.frame is None:
            QMessageBox.warning(self, "Peringatan", "Tidak ada gambar yang ditangkap. Pastikan kamera aktif.")
            return
            
        try:
            height = float(self.height_input.text())
            weight = float(self.weight_input.text())
            if height <= 0 or weight <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.critical(self, "Input Salah", "Masukkan tinggi dan berat badan yang valid (angka positif).")
            return
            
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        
        if not results.pose_landmarks:
            QMessageBox.warning(self, "Gagal", "Tidak dapat mendeteksi postur tubuh Anda. Pastikan Anda terlihat jelas.")
            return
            
        landmarks = results.pose_landmarks.landmark
        valid, msg = validate_pose(landmarks)
        
        if not valid:
            QMessageBox.warning(self, "Pose Tidak Valid", msg)
            return
        
        measurements, current_scale = calculate_measurements(landmarks, height, weight, self.calibrated_scale_factor)
        
        if measurements:
            self.show_results(measurements, self.frame, results)
            self.play_sound("capture.wav")
        else:
            QMessageBox.warning(self, "Pengukuran Gagal", "Terjadi masalah saat menghitung pengukuran. Coba lagi.")
        
    def show_results(self, measurements, frame, results):
        result_text = "HASIL PENGUKURAN TUBUH ANDA\n\n"
        result_text += "\n".join([f"{k}: {v} cm" for k, v in measurements.items()])
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        drawing.draw_landmarks(
            rgb, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
            DrawingSpec(color=(0, 255, 0), thickness=3)
        )
        
        self.display_image(rgb)
        self.results_label.setText(result_text)
        
        QMessageBox.information(
            self,
            "Pengukuran Selesai",
            "Pengukuran berhasil! Hasil ditampilkan di bawah.\n\n"
            "Catatan untuk Akurasi Maksimal:\n"
            "- Berdiri tegak lurus menghadap kamera.\n"
            "- Kenakan pakaian ketat atau yang pas di badan.\n"
            "- Pastikan pencahayaan terang dan merata.\n"
            "- Jarak dari kamera sekitar 1.5 - 2.5 meter.\n"
            "Beberapa pengukuran (seperti Krong, Pesak) tidak dapat dihitung otomatis karena keterbatasan sensor 2D atau definisi pengukuran yang kompleks."
        )
        
    def start_calibration(self):
        try:
            height = float(self.height_input.text())
            weight = float(self.weight_input.text())
            if height <= 0 or weight <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.critical(self, "Input Salah", "Masukkan tinggi dan berat badan yang valid untuk kalibrasi.")
            return

        self.calibrating = True
        self.calibration_frames = []
        self.calibrated_scale_factor = None
        self.countdown_start_time = None
        self.status_label.setText(f"KALIBRASI: Berdirilah dalam pose normal selama {self.countdown_seconds} detik.")
        self.calibrate_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)
        self.auto_capture_btn.setEnabled(False)
        self.play_sound("start.wav")
        
    def finish_calibration(self):
        self.calibrating = False
        self.calibrate_btn.setEnabled(True)
        self.capture_btn.setEnabled(True)
        self.auto_capture_btn.setEnabled(True)
        self.countdown_start_time = None

        if len(self.calibration_frames) < 20:
            self.status_label.setText("Kalibrasi gagal - tidak cukup frame valid. Coba lagi.")
            self.calibrated_scale_factor = None
            self.play_sound("fail.wav")
            return
            
        try:
            user_height_cm = float(self.height_input.text())
            user_weight_kg = float(self.weight_input.text())
            
            scale_factors = []
            for frame, landmarks in self.calibration_frames:
                # Perhatikan: di sini kita tetap panggil calculate_measurements dengan None
                # agar skala dihitung ulang per frame dari tinggi 2D
                _, scale = calculate_measurements(landmarks, user_height_cm, user_weight_kg, scale_factor_pixel_to_cm=None)
                if scale:
                    scale_factors.append(scale)
            
            if scale_factors:
                self.calibrated_scale_factor = np.mean(scale_factors)
                self.status_label.setText(f"Kalibrasi selesai! Skala kamera (cm/unit MP): {self.calibrated_scale_factor:.2f}. Sistem lebih akurat.")
                self.play_sound("calibrated.wav")
            else:
                self.status_label.setText("Kalibrasi gagal - tidak dapat menghitung skala yang konsisten.")
                self.calibrated_scale_factor = None
                self.play_sound("fail.wav")

        except Exception as e:
            self.status_label.setText(f"Error selama kalibrasi: {e}")
            self.calibrated_scale_factor = None
            self.play_sound("fail.wav")
        
    def average_measurements_from_history(self):
        if not self.measurement_history:
            return None

        aggregated_measurements = {}

        for landmarks, height, weight in self.measurement_history:
            # Tetap gunakan calibrated_scale_factor di sini
            current_measurements, _ = calculate_measurements(landmarks, height, weight, self.calibrated_scale_factor)
            # Filter out non-numeric measurements for averaging (like "Tidak dapat diukur")
            numeric_measurements = {k: v for k, v in current_measurements.items() if isinstance(v, (int, float))}

            if numeric_measurements:
                for key, value in numeric_measurements.items():
                    if key not in aggregated_measurements:
                        aggregated_measurements[key] = []
                    aggregated_measurements[key].append(value)
        
        averaged_results = {}
        for key, values in aggregated_measurements.items():
            if values:
                averaged_results[key] = round(np.mean(values), 1)
        
        # Re-add the non-numeric measurements (like "Tidak dapat diukur")
        # Assuming all measurements are available in all frames if valid
        if self.measurement_history:
            # Take non-numeric values from the last valid measurement, as they are static strings
            last_measurements, _, _ = self.measurement_history[-1]
            non_numeric_keys = [k for k, v in calculate_measurements(last_measurements, 170, 70, self.calibrated_scale_factor)[0].items() if not isinstance(v, (int, float))]
            for key in non_numeric_keys:
                averaged_results[key] = calculate_measurements(last_measurements, 170, 70, self.calibrated_scale_factor)[0][key]
        
        return averaged_results

    def toggle_auto_capture(self):
        self.auto_capture = not self.auto_capture
        self.valid_pose_start = None
        self.countdown_start_time = None
        self.measurement_history = []
        
        if self.auto_capture:
            self.auto_capture_btn.setStyleSheet("background-color: #4CAF50; color: white;")
            self.status_label.setText(f"Mode Otomatis Aktif: Mencari pose valid untuk {self.countdown_seconds} detik...")
            self.capture_btn.setEnabled(False)
            self.calibrate_btn.setEnabled(False)
        else:
            self.auto_capture_btn.setStyleSheet("")
            self.status_label.setText("Mode Manual: Tekan tombol 'Ambil Pengukuran Manual'.")
            self.capture_btn.setEnabled(True)
            self.calibrate_btn.setEnabled(True)
    
    def play_sound(self, filename):
        # NOTE: For this to work, you need to have a 'sounds' directory
        # in the same location as your script, containing 'success.wav',
        # 'start.wav', 'calibrated.wav', and 'fail.wav'.
        # Example: C:/your_app/sounds/success.wav
        filepath = f"./sounds/{filename}"
        media_content = QMediaContent(QUrl.fromLocalFile(filepath))
        self.player.setMedia(media_content)
        self.player.play()

    def display_image(self, image):
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qt_img = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.img_label.width(), self.img_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.img_label.setPixmap(pixmap)
        
    def closeEvent(self, event):
        if self.capture and self.capture.isOpened():
            self.capture.release()
        pose.close()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    font = app.font()
    font.setPointSize(10)
    app.setFont(font)
    
    win = BodyMeasureWebcam()
    win.resize(1000, 800)
    win.show()
    sys.exit(app.exec_())