# Laporan Pemeriksaan Proyek

Dibuat saat pengemasan. Lingkungan: Python 3.12.3, TensorFlow 2.21, OpenCV 4.14 (headless), scikit-learn 1.9, Gradio 6.32, CPU 1 core, RAM 3 GB.

| Pemeriksaan | Hasil |
|---|---|
| `python -m compileall src scripts app tests` | Lulus |
| Import seluruh modul `src.*` dan `app.*` (14 modul) | Lulus |
| Kesesuaian struktur dengan spesifikasi | Semua file Python/konfigurasi/notebook ada; folder hasil dibuat dengan `.gitkeep` |
| `pytest tests/ -v` | **46 lulus, 0 gagal** (±15 dtk, tanpa FER2013) |
| Smoke test skrip 01–06 | Semua exit code 0, pada dataset sintetis kecil dan EfficientNetB0 berbobot acak (di luar paket) |
| `python -m app.demo` tanpa model | Server naik (HTTP 200), pesan "model belum dilatih", tanpa prediksi |

## Cakupan tes
* Data: loader folder (pemetaan berdasar nama), loader CSV, error informatif, split stratified/reproducible, deteksi kebocoran dan perubahan dataset.
* Preprocessing: bentuk/rentang, efek CLAHE, ekuivalensi gray/RGB, fallback detektor wajah, konsistensi batch.
* Fitur: dimensi 1280, mode inferensi deterministik, ekstraksi berbatch, simpan/muat, penolakan `fine_tune`.
* WKELM: kernel vs scikit-learn, bobot W1/W2, solusi Cholesky = rumus Zong, efek bobot, multikelas, probabilitas, simpan/muat.
* RFO: fungsi bola tergeser, batas, reprodusibilitas, riwayat, nilai tak hingga.
* Pipeline: end-to-end mini, anggaran baseline setara, test tidak dipakai optimasi, metrik kasus tepi, robustness, grafik, skrip 01 via subprocess, prediktor aplikasi.

## Yang BELUM diverifikasi
Bobot ImageNet, FER2013 asli, MTCNN, kamera fisik, dataset eksternal, dan hasil ilmiah apa pun. Lihat README bagian 17.

## Temuan selama pengembangan (sudah diperbaiki)
* Wheel OpenCV 5.x tidak membawa Haar cascade → versi dibatasi `<5` dan pencarian cascade dibuat robust dengan pesan error informatif.
* Seed Keras tidak diterapkan sehingga ekstraktor berbobot acak berbeda antar-proses → `set_seed` kini memanggil `keras.utils.set_random_seed`.
* `max_train_samples` semula hanya berlaku di mode subsample → kini berlaku di semua mode.
