import os
import sys
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog

# Tambahkan path src ke sys.path agar bisa import modul
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_collector import collect_images
from trainer import train
from recognizer import recognize


def run_in_thread(target, *args, **kwargs):
    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread


class FaceRecognitionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition App")
        self.geometry("400x220")
        self.resizable(False, False)

        self._build_widgets()

    def _build_widgets(self):
        title_label = tk.Label(
            self,
            text="Face Recognition (GUI)",
            font=("Segoe UI", 14, "bold"),
        )
        title_label.pack(pady=(15, 5))

        desc_label = tk.Label(
            self,
            text="Pilih aksi di bawah:\n1) Kumpulkan dataset\n2) Train model\n3) Pengenalan wajah",
            font=("Segoe UI", 9),
            justify="center",
        )
        desc_label.pack(pady=(0, 10))

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=5)

        collect_btn = tk.Button(
            btn_frame,
            text="1. Kumpulkan Dataset",
            width=20,
            command=self.on_collect_dataset,
        )
        collect_btn.grid(row=0, column=0, padx=5, pady=5)

        train_btn = tk.Button(
            btn_frame,
            text="2. Train Model",
            width=20,
            command=self.on_train_model,
        )
        train_btn.grid(row=1, column=0, padx=5, pady=5)

        recog_btn = tk.Button(
            btn_frame,
            text="3. Pengenalan Wajah",
            width=20,
            command=self.on_recognize,
        )
        recog_btn.grid(row=2, column=0, padx=5, pady=5)

        info_label = tk.Label(
            self,
            text="Catatan: jendela kamera akan muncul terpisah.\n"
            "Tekan 'q' di jendela kamera untuk menutupnya.",
            font=("Segoe UI", 8),
            justify="center",
        )
        info_label.pack(pady=(10, 0))

    def on_collect_dataset(self):
        try:
            user_id = simpledialog.askinteger(
                "User ID", "Masukkan User ID (angka, misal 1):", minvalue=1
            )
            if user_id is None:
                return
            user_name = simpledialog.askstring(
                "User Name", "Masukkan nama user:", initialvalue=f"user_{user_id}"
            )
            if not user_name:
                messagebox.showwarning("Input tidak valid", "Nama user tidak boleh kosong.")
                return

            def task():
                collect_images(user_id=user_id, user_name=user_name)
                messagebox.showinfo(
                    "Selesai",
                    f"Pengambilan dataset untuk {user_name} (ID {user_id}) selesai.",
                )

            run_in_thread(task)
        except Exception as exc:  # pragma: no cover - GUI-only
            messagebox.showerror("Error", f"Gagal mengumpulkan dataset:\n{exc}")

    def on_train_model(self):
        def task():
            try:
                train()
                messagebox.showinfo(
                    "Selesai",
                    "Training model selesai. Model dan label tersimpan di folder models.",
                )
            except Exception as exc:  # pragma: no cover - GUI-only
                messagebox.showerror("Error", f"Gagal training model:\n{exc}")

        run_in_thread(task)

    def on_recognize(self):
        def task():
            try:
                recognize()
            except Exception as exc:  # pragma: no cover - GUI-only
                messagebox.showerror("Error", f"Gagal menjalankan pengenalan wajah:\n{exc}")

        run_in_thread(task)


if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()


