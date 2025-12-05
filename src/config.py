import os
import cv2

# Basis direktori proyek (root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folder untuk menyimpan dataset gambar wajah
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Folder untuk menyimpan model yang sudah ditraining
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Path file model
MODEL_PATH = os.path.join(MODEL_DIR, "face_model.xml")

# Path file label (mapping antara ID dan nama user)
LABELS_PATH = os.path.join(MODEL_DIR, "labels.npy")

# Ukuran gambar wajah yang digunakan untuk training / recognition
FACE_WIDTH = 200
FACE_HEIGHT = 200

# Jumlah minimal sampel per wajah saat collect data
MIN_SAMPLES_PER_USER = 30

# Cascade classifier untuk deteksi wajah
# Gunakan file dari instalasi OpenCV (lebih reliable)
_opencv_cascade = os.path.join(
    os.path.dirname(cv2.__file__),
    'data',
    'haarcascade_frontalface_default.xml'
)

_local_cascade = os.path.join(
    os.path.dirname(__file__),
    "haarcascade_frontalface_default.xml",
)

# Prioritas: gunakan dari OpenCV jika ada, jika tidak baru coba file lokal
if os.path.exists(_opencv_cascade):
    HAAR_CASCADE_PATH = _opencv_cascade
elif os.path.exists(_local_cascade):
    # Cek apakah file lokal valid (bukan placeholder)
    try:
        with open(_local_cascade, 'r', encoding='utf-8') as f:
            content = f.read(500)
            # File valid jika mengandung tag XML cascade
            if 'opencv_storage' in content or ('<cascade' in content.lower() and '<?xml' in content):
                HAAR_CASCADE_PATH = _local_cascade
            else:
                # File adalah placeholder, tetap gunakan OpenCV meski tidak ada
                HAAR_CASCADE_PATH = _opencv_cascade
    except Exception:
        HAAR_CASCADE_PATH = _opencv_cascade
else:
    # Fallback ke file lokal (meski mungkin tidak valid)
    HAAR_CASCADE_PATH = _local_cascade

# Pastikan folder-folder penting ada
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


