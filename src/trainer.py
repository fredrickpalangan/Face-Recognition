import os
import sys
import cv2
import numpy as np

# Tambahkan path src ke sys.path agar bisa import modul
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATASET_DIR, MODEL_PATH, LABELS_PATH


def load_images_and_labels():
    face_samples = []
    ids = []
    label_names = {}
    current_label_id = 0

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            path = os.path.join(root, file)
            # Nama folder user_x => ambil x sebagai id, nama file sebagai nama
            folder_name = os.path.basename(root)
            if folder_name.startswith("user_"):
                numeric_id = int(folder_name.split("_")[1])
            else:
                numeric_id = current_label_id

            if numeric_id not in label_names:
                label_names[numeric_id] = folder_name
                current_label_id += 1

            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            face_samples.append(img)
            ids.append(numeric_id)

    return face_samples, np.array(ids), label_names


def train():
    faces, ids, label_names = load_images_and_labels()
    if len(faces) == 0:
        print("Tidak ada data wajah yang ditemukan di folder dataset.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, ids)

    recognizer.write(MODEL_PATH)
    np.save(LABELS_PATH, label_names)

    print(f"Model tersimpan di: {MODEL_PATH}")
    print(f"Label tersimpan di: {LABELS_PATH}")


if __name__ == "__main__":
    train()


