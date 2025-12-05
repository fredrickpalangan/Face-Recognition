import os
import sys
import cv2
import numpy as np

# Tambahkan path src ke sys.path agar bisa import modul
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    HAAR_CASCADE_PATH,
    MODEL_PATH,
    LABELS_PATH,
    FACE_WIDTH,
    FACE_HEIGHT,
)


def load_labels():
    if not os.path.exists(LABELS_PATH):
        print("File label tidak ditemukan. Jalankan trainer.py terlebih dahulu.")
        return {}
    data = np.load(LABELS_PATH, allow_pickle=True).item()
    return data


def recognize():
    if not os.path.exists(MODEL_PATH):
        print("Model tidak ditemukan. Jalankan trainer.py terlebih dahulu.")
        return

    labels = load_labels()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera.")
        return

    print("Mulai pengenalan wajah. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y : y + h, x : x + w]
            roi_gray_resized = cv2.resize(roi_gray, (FACE_WIDTH, FACE_HEIGHT))

            id_, conf = recognizer.predict(roi_gray_resized)
            # Semakin kecil conf berarti semakin yakin
            if conf < 80:
                name = labels.get(id_, f"User_{id_}")
                text = f"{name} ({conf:.0f})"
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize()


