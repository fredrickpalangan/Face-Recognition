## Face Recognition (Python, OpenCV)

Proyek ini adalah contoh **project menengah** untuk pengenalan wajah menggunakan **Python** dan **OpenCV** dengan algoritma **LBPH (Local Binary Patterns Histograms)**.

### Fitur
- **Pengambilan dataset wajah** dengan webcam.
- **Training model** pengenalan wajah menggunakan LBPH Face Recognizer.
- **Pengenalan wajah real-time** dari webcam.
- **GUI sederhana (Tkinter)** untuk memudahkan penggunaan (tanpa banyak perintah terminal).

### Struktur Proyek
- `src/`
  - `dataset_collector.py` — skrip untuk mengumpulkan gambar wajah per user.
  - `trainer.py` — skrip untuk melatih model pengenalan wajah.
  - `recognizer.py` — skrip untuk menjalankan pengenalan wajah real-time.
  - `config.py` — konfigurasi umum (path dataset, path model, ukuran gambar, dll).
  - `app_gui.py` — aplikasi GUI sederhana berbasis Tkinter.

### Persiapan Lingkungan
1. Buat dan aktifkan virtual environment (opsional tapi direkomendasikan).
2. Install dependensi:

```bash
pip install -r requirements.txt
```

> Catatan: Untuk beberapa sistem, mungkin perlu menambahkan paket tambahan seperti `opencv-contrib-python` (sudah dimasukkan di `requirements.txt`).

### Cara Pakai

1. **Kumpulkan Dataset Wajah**

```bash
python src/dataset_collector.py --user_id 1 --user_name "NamaAnda"
```

Skrip akan membuka jendela webcam dan menyimpan beberapa gambar wajah ke dalam folder dataset.

2. **Training Model**

```bash
python src/trainer.py
```

Skrip akan membaca semua gambar di folder dataset, melatih model LBPH, dan menyimpan model ke file (mis. `models/face_model.xml`).

3. **Jalankan Pengenalan Wajah Real-Time**

```bash
python src/recognizer.py
```

Skrip akan membuka webcam dan mencoba mengenali wajah berdasarkan model yang sudah dilatih.

### Catatan Tambahan
- Pastikan webcam berfungsi dengan baik.
- Pencahayaan yang cukup akan meningkatkan akurasi pengenalan.
- Anda dapat menambahkan lebih banyak user dengan menjalankan ulang `dataset_collector.py` dengan `--user_id` dan `--user_name` yang berbeda, lalu melatih ulang model dengan `trainer.py`.

### Menggunakan GUI (Disarankan untuk Pemula)

Anda juga bisa memakai antarmuka grafis (GUI) sederhana tanpa banyak mengetik perintah:

```bash
python src/app_gui.py
```

Di dalam aplikasi GUI:
- Klik **"Kumpulkan Dataset"** untuk merekam wajah user baru (akan diminta mengisi ID dan nama).
- Klik **"Train Model"** setelah ada data di folder `dataset/` untuk melatih model.
- Klik **"Pengenalan Wajah"** untuk membuka kamera dan mengenali wajah berdasarkan model yang sudah dilatih.


