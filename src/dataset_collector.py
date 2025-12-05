import argparse
import os
import sys
import cv2

# Tambahkan path src ke sys.path agar bisa import modul
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATASET_DIR,
    HAAR_CASCADE_PATH,
    FACE_WIDTH,
    FACE_HEIGHT,
    MIN_SAMPLES_PER_USER,
)


def collect_images(user_id: int, user_name: str) -> None:
    user_folder = os.path.join(DATASET_DIR, f"user_{user_id}")
    os.makedirs(user_folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera.")
        return

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if face_cascade.empty():
        print(f"ERROR: Tidak bisa memuat cascade classifier dari: {HAAR_CASCADE_PATH}")
        print("Pastikan file haarcascade_frontalface_default.xml tersedia.")
        cap.release()
        return
    
    count = 0

    print(
        f"Mulai pengambilan dataset untuk {user_name} (ID: {user_id}). "
        f"Tekan 'q' untuk keluar."
    )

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

            img_path = os.path.join(user_folder, f"{user_name}_{count}.jpg")
            cv2.imwrite(img_path, roi_gray_resized)
            count += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{user_name} #{count}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if count >= MIN_SAMPLES_PER_USER:
            print("Cukup sampel terkumpul, menghentikan pengambilan.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai. Total gambar tersimpan: {count}")
    print(f"Gambar disimpan di: {user_folder}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Koleksi dataset wajah menggunakan webcam."
    )
    parser.add_argument(
        "--user_id",
        type=int,
        required=True,
        help="ID numerik user (misal 1, 2, 3).",
    )
    parser.add_argument(
        "--user_name",
        type=str,
        required=True,
        help="Nama user (untuk penamaan file).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    collect_images(args.user_id, args.user_name)


