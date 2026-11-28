# FER-WKELM-RFO

Sistem **Facial Expression Recognition** pada dataset **FER2013** dengan kombinasi:

1. **EfficientNetB0** (pretrained ImageNet) sebagai *feature extractor* (1280-d, Global Average Pooling),
2. **Weighted Kernel Extreme Learning Machine (WKELM)** sebagai classifier (kernel RBF, class weighting),
3. **Red Fox Optimizer (RFO)** untuk mencari hyperparameter `C` dan `gamma` WKELM.

Proyek ini juga memuat baseline (Grid Search, Optuna, SVM RBF, Softmax), ablation study, robustness testing, dan aplikasi webcam real-time (OpenCV + Gradio).

> **Status hasil:** repositori ini berisi kode, bukan hasil eksperimen. Tidak ada angka akurasi yang ditulis di sini. Semua hasil dihasilkan ketika Anda menjalankan pipeline pada dataset Anda sendiri. Baca bagian [Keterbatasan](#17-keterbatasan-implementasi) sebelum mengutip hasil.

---

## 1. Tujuan penelitian

* Mengevaluasi apakah classifier WKELM berbobot kelas, dengan hyperparameter dioptimasi RFO, layak untuk FER2013 yang tidak seimbang (objektif: **Macro-F1** pada validation).
* Membandingkan secara adil terhadap Grid Search, Optuna (TPE), SVM RBF, dan Softmax.
* Mengukur kontribusi komponen lewat ablation (CLAHE, class weighting, RFO) dan ketahanan terhadap gangguan visual.
* Menyediakan demo real-time webcam dengan pipeline preprocessing yang identik dengan training.

## 2. Arsitektur sistem

```
 gambar 48x48 gray ──► [wajah?: Haar/MTCNN, opsional] ──► [CLAHE] ──► resize 224x224 ──► 3 kanal
                                                                                            │
                                                         EfficientNetB0 (ImageNet, tanpa head, GAP) ◄┘
                                                                    │ 1280-d
                              standardisasi (fit di train) ──► WKELM (RBF, bobot W1/W2) ──► skor 7 kelas ──► argmax
                                                                    ▲
                      RFO mencari (C, gamma) di ruang log10, fitness = Macro-F1 validation
```

## 3. Struktur direktori

```
fer-wkelm-rfo/
├── configs/default.yaml      # SEMUA parameter eksperimen
├── data/{raw/fer2013, processed, features, splits, metadata}
├── src/                      # data, preprocessing, features, wkelm, rfo, baselines, metrics, evaluation, visualization, utils
├── scripts/                  # 01..06 (pipeline); _common.py = helper
├── app/                      # demo.py, camera.py, predictor.py, ui.py
├── notebooks/                # eksplorasi data, analisis hasil
├── models/                   # dihasilkan oleh scripts/03
├── results/{replikasi_penuh, replikasi_subsampel, ablation, robustness, figures}
└── tests/                    # pytest (data sintetis, tidak butuh FER2013)
```

File `.npy`, model, dan gambar hasil **tidak** disertakan; semuanya dibuat saat pipeline dijalankan.

## 4. Teknologi

Python 3.10–3.12, NumPy, SciPy, scikit-learn, TensorFlow/Keras (EfficientNetB0), OpenCV, Optuna, Matplotlib/Seaborn, Gradio, PyYAML, pytest. Diuji dengan Python 3.12, TensorFlow 2.21, OpenCV 4.14, Gradio 6.32.

## 5. Instalasi environment

```bash
cd fer-wkelm-rfo
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt      # CPU saja: ganti tensorflow dengan tensorflow-cpu
pytest tests/ -v                     # verifikasi instalasi
```

Catatan: unduhan pertama bobot ImageNet EfficientNetB0 memerlukan internet (±16 MB, tersimpan di `~/.keras/models`). `opencv-python` dibatasi `<5` karena wheel OpenCV 5.x tidak membawa file Haar cascade.

## 6. Persiapan dataset

Letakkan FER2013 sendiri di `data/raw/fer2013/` (atau ubah `paths.raw_dataset`). Dua format didukung dan dideteksi otomatis:

```
(1) Folder                                  (2) CSV
data/raw/fer2013/train/angry/*.png          data/raw/fer2013/fer2013.csv
data/raw/fer2013/train/disgust/...          (kolom: emotion, pixels, Usage)
data/raw/fer2013/test/<kelas>/*.png
```

* Label kanonik: 0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral.
* **Perhatian:** urutan alfabet folder Kaggle (… happy, neutral, sad, surprise) berbeda dari urutan kanonik. Loader memetakan lewat **nama folder**, bukan indeks alfabet. Nama folder tak dikenal menimbulkan error yang menunjuk ke `dataset.folder_aliases`.
* Pada CSV, test resmi = `PublicTest` + `PrivateTest`; `Training` menjadi train pool.
* Dataset tidak pernah diunduh otomatis maupun dimodifikasi.

## 7. Membuat split

```bash
python scripts/01_make_splits.py
```

Validation (default 10%) diambil secara stratified dari **train resmi**; test resmi dipertahankan utuh. Hasil: `data/splits/split_seed42.json` (indeks + fingerprint dataset), `data/metadata/dataset_info.json`, `class_mapping.json`, dan `results/figures/class_distribution.png`. Fingerprint mencegah split dipakai pada dataset yang berubah.

## 8. Preprocessing dan ekstraksi fitur

```bash
python scripts/02_extract_features.py                # mode subsample (default, hemat memori)
python scripts/02_extract_features.py --mode full    # semua gambar
python scripts/02_extract_features.py --no-clahe --out-dir data/features/variant_noclahe   # varian ablasi
```

Pipeline (`src/preprocessing.py`): grayscale → [deteksi wajah + crop, default **mati** karena FER2013 sudah berupa crop; fallback ke gambar asli bila gagal] → [CLAHE] → resize 224×224 → 3 kanal. Keluaran float32 rentang 0–255; normalisasi EfficientNetB0 dilakukan di dalam model Keras (`preprocess_input` untuk EfficientNet adalah fungsi identitas). Konfigurasi preprocessing disimpan ke `models/preprocessing_config.json` dan **dibaca ulang oleh aplikasi webcam** agar konsisten.

## 9. Training WKELM + RFO

```bash
python scripts/03_train_wkelm_rfo.py                 # atur --iterations / --population bila perlu
```

Alur: muat fitur train+val (**test tidak dimuat**) → RFO mengusulkan (C, gamma) → WKELM dilatih pada train → Macro-F1 validation = fitness → ulangi → latih ulang WKELM final dengan parameter terbaik → kalibrasi temperatur pada validation. Keluaran: `models/wkelm_best.npz`, `rfo_history.json`, `model_config.json`, dan grafik konvergensi.

**Memori:** KELM memakai matriks kernel N×N. Default `wkelm.max_train_samples: 6000` (±1 GB puncak untuk laptop 8 GB). Estimasi puncak ≈ 3·N²·8 byte (float64). Memakai seluruh ±25 ribu sampel train membutuhkan puluhan GB; set `null` hanya bila RAM mencukupi (atau `dtype: float32` dengan kewaspadaan numerik).

## 10. Evaluasi

```bash
python scripts/04_evaluate.py
```

Test resmi dievaluasi **sekali**, setelah parameter final ditetapkan. Metrik: Accuracy, Precision/Recall (macro & weighted), Macro-F1, Weighted-F1, ROC-AUC one-vs-rest (dari skor keputusan mentah; kelas tanpa positif/negatif dilewati), Confusion Matrix. Keluaran di `results/replikasi_subsampel/` atau `results/replikasi_penuh/` (JSON + CSV) dan `results/figures/` (confusion matrix, ROC).

## 11. Ablation study dan baseline

```bash
python scripts/05_ablation.py                       # semua bagian
python scripts/05_ablation.py --skip clahe          # lewati bagian tertentu
```

* **Optimizer:** WKELM+RFO vs +Grid Search vs +Optuna(TPE). Anggaran evaluasi Grid dan Optuna **disamakan** dengan jumlah evaluasi nyata RFO.
* **Classifier:** WKELM vs SVM RBF vs Softmax (anggaran dikonfigurasi di `baselines.*`, berbeda per model dan dicatat di tabel).
* **Ablation:** dengan/tanpa CLAHE (fitur varian diekstrak otomatis), dengan/tanpa class weighting (RFO diulang), dengan/tanpa RFO (parameter default dari konfigurasi).
* Semua metode memakai split dan fitur yang sama; optimasi hanya pada validation; waktu optimasi dan training dicatat. Skrip tidak menarik kesimpulan otomatis.

## 12. Robustness testing

```bash
python scripts/06_robustness.py
```

Gangguan sintetis pada gambar test (subsampel stratified, `robustness.max_test_samples`): kecerahan, kontras, oklusi (kotak hitam), derau Gaussian, blur. Jenis dan level diatur di `robustness.perturbations`. Hasil: `results/robustness/robustness_results.{csv,json}` dan `results/figures/robustness.png`.

Uji dataset eksternal bersifat opsional (`robustness.external.enabled`). Pemetaan kelas **harus eksplisit** lewat `label_map`; kelas yang tidak terpetakan dilewati, tidak diasumsikan identik dengan FER2013. Dataset lain berbeda dalam resolusi, kondisi akuisisi, pelabelan, dan definisi kelas, sehingga skornya tidak sebanding langsung dengan test FER2013.

## 13. Aplikasi webcam

```bash
python -m app.demo                 # antarmuka Gradio (http://127.0.0.1:7860)
python -m app.demo --mode opencv   # jendela OpenCV, tekan q untuk keluar
```

* Tab *Webcam* (streaming) dan *Upload Gambar*; bounding box, label emosi, dan confidence.
* Deteksi wajah memakai Haar Cascade (default) atau MTCNN (`pip install mtcnn`, atur `preprocessing.webcam_face_detection.method`).
* Jika model belum dilatih, aplikasi menampilkan instruksi dan **tidak membuat prediksi apa pun**.
* **Confidence** adalah pseudo-probabilitas `softmax(skor/T)` dengan T dikalibrasi pada validation (lihat bagian 14). Bukan probabilitas sebenarnya.
* Jika webcam tidak terbuka: periksa izin kamera dan `app.camera_index`.

## 14. Penjelasan algoritma

### 14.1 WKELM (varian: Weighted ELM versi kernel, Zong et al., 2013)

Masalah optimisasi:

```
min  ½‖β‖² + C · ½ Σᵢ Wᵢᵢ ‖ξᵢ‖²     s.t.  h(xᵢ)β = tᵢᵀ − ξᵢᵀ
```

Dengan β = Hᵀα dan KKT diperoleh `(I/C + WΩ) α = W T`, ekuivalen `(Ω + W⁻¹/C) α = T`, dengan Ω_ij = K(xᵢ,xⱼ) = exp(−γ‖xᵢ−xⱼ‖²). Bentuk kedua simetrik positif-definit sehingga diselesaikan dengan Cholesky (jitter bertahap bila perlu). Prediksi: `f(x) = [K(x,x₁)…K(x,x_N)] α`, kelas = argmax. Target berkode +1/−1.

Bobot (diagonal W), per kelas c dengan jumlah sampel #c:
* **W1:** `1/#c`
* **W2 (default):** `0.618/#c` bila #c di atas rata-rata, selain itu `1/#c`

Bobot masuk langsung ke persamaan training (diuji: solusi Cholesky cocok dengan `(I/C + WΩ)⁻¹ W T`; bobot mengubah α dan meningkatkan recall kelas minoritas pada data sintetis).

**Probabilitas:** keluaran WKELM adalah skor regresi, bukan probabilitas. `predict_proba` memakai *temperature scaling* (Guo et al., 2017) pada validation set. Hasilnya pseudo-probabilitas terkalibrasi tanpa jaminan teoretis; ia hanya tersedia bila temperatur telah dikalibrasi.

### 14.2 Red Fox Optimizer (Połap & Woźniak, 2021)

Ruang pencarian: `[log10 C, log10 γ]`, dinormalisasi ke [0,1]². Per iterasi:

1. **Fase global:** `xᵢ ← xᵢ + α·sign(x_best − xᵢ)`, α ~ U(0, ‖xᵢ − x_best‖).
2. **Fase lokal:** bila μ ~ U(0,1) > 0,75 rubah mendekati mangsa: radius `r = a·sin φ₀/φ₀`, a ~ U(0; 0,2), langkah dalam koordinat sferis `a·r·(Σ sin φₖ + cos φⱼ)`.
3. **Reproduksi/nomad:** 5% rubah terburuk diganti; k ~ U(0,1): k ≥ 0,45 → posisi acak baru (nomad); selain itu `k·(x_α₁ + x_α₂)/2`. Pusat dan diameter habitat dicatat.

Semua konstanta dapat diubah di `rfo.*`. **Ini bukan algoritma FOX (Mohammed & Rashid, 2023)** yang berbeda. Lihat keterbatasan untuk asumsi implementasi.

## 15. Konfigurasi

Seluruh parameter ada di `configs/default.yaml` (path, ukuran input, seed, batch, split, CLAHE, MTCNN/Haar, WKELM, RFO, rentang C/γ, baseline, robustness, aplikasi). Gunakan `--config path.yaml` dan `--seed N` pada setiap skrip. Mode `--mode subsample` (default) membatasi jumlah gambar per split; `--mode full` memakai semuanya; hasil masing-masing disimpan di folder terpisah.

## 16. Referensi ilmiah

Referensi 1–2 dan 7 diverifikasi lewat pencarian saat pembuatan proyek; sisanya dari pengetahuan penulis. **Periksa sendiri detail bibliografi sebelum dikutip.**

1. Zong, W., Huang, G.-B., & Chen, Y. (2013). Weighted extreme learning machine for imbalance learning. *Neurocomputing*, 101, 229–242. doi:10.1016/j.neucom.2012.08.010
2. Połap, D., & Woźniak, M. (2021). Red fox optimization algorithm. *Expert Systems with Applications*, 166, 114107. doi:10.1016/j.eswa.2020.114107
3. Huang, G.-B., Zhou, H., Ding, X., & Zhang, R. (2012). Extreme learning machine for regression and multiclass classification. *IEEE Trans. Systems, Man, and Cybernetics–Part B*, 42(2), 513–529.
4. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
5. Goodfellow, I. J., et al. (2015). Challenges in representation learning: A report on three machine learning contests. *Neural Networks*, 64, 59–63.
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
7. Natarajan, R., et al. (2022). Energy and distance based multi-objective red fox optimization algorithm in wireless sensor network. *Sensors*, 22(10), 3761. (ringkasan persamaan RFO yang dipakai sebagai rujukan implementasi)
8. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In *Graphics Gems IV*, 474–485.
9. Zhang, K., et al. (2016). Joint face detection and alignment using multitask cascaded convolutional networks. *IEEE Signal Processing Letters*, 23(10), 1499–1503.
10. Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. *CVPR*.
11. Akiba, T., et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.

## 17. Keterbatasan implementasi

1. **RFO:** teks asli (Elsevier) tidak diakses langsung; persamaan diambil dari ringkasan pada makalah Sensors 2022. Asumsi/ambiguitas: penerimaan posisi bersifat *greedy*; langkah lokal memakai faktor `a·r` seperti tertulis (a muncul dua kali); reproduksi `k·(x₁+x₂)/2` dihitung pada koordinat log10 sehingga condong ke titik asal koordinat; habitat dicatat tetapi tidak dipakai untuk nomad. Bandingkan dengan makalah asli sebelum mengklaim kesesuaian penuh.
2. **WKELM:** formulasi (fungsi objektif, bobot W1/W2) diverifikasi lewat makalah sekunder yang mengutip Zong et al.; turunan KKT dilakukan sendiri dan diuji numerik. Teks asli tidak diakses langsung.
3. **Probabilitas** hanya pseudo-probabilitas terkalibrasi (temperature scaling); bisa tidak akurat untuk wajah/kondisi di luar FER2013.
4. **Memori:** KELM O(N²); pada laptop 8 GB training dibatasi subsampel (default 6000). Hasil "replikasi penuh" tidak dapat diperoleh pada mesin tersebut kecuali RAM besar.
5. **Fitur:** bobot ImageNet belum diuji di lingkungan pembuatan (tanpa akses unduhan); uji memakai bobot acak untuk validasi arsitektur dan alur. Gambar 48×48 diperbesar ke 224×224 (informasi tidak bertambah). Fine-tuning tidak diimplementasikan (`fine_tune: true` menimbulkan error, bukan diabaikan diam-diam).
6. **Deteksi wajah:** default Haar; MTCNN adalah jalur opsional yang **belum diuji** (paket tidak dipasang). FER2013 memiliki derau label yang cukup tinggi, dan domain webcam berbeda dari FER2013, sehingga performa real-time bisa jauh berbeda dari skor test.
7. **Aplikasi webcam:** logika prediktor diuji otomatis, UI Gradio dibangun dan dijalankan, tetapi streaming dari kamera fisik tidak dapat diuji di lingkungan pembuatan. API Gradio sering berubah antarversi (diuji 6.32).
8. **Ablation:** satu seed, tanpa uji signifikansi; anggaran evaluasi antar-classifier berbeda. Ulangi dengan beberapa `--seed` sebelum menyimpulkan.
9. **Robustness:** gangguan sintetis; bukan pengganti uji lapangan. Uji dataset eksternal belum diuji dengan data nyata.
10. Hasil eksperimen apa pun yang terlihat di folder `results/` milik Anda adalah hasil eksekusi Anda, bukan bagian dari paket ini.

## 18. Troubleshooting

| Masalah | Solusi |
|---|---|
| `DatasetFormatError: Dataset tidak ditemukan` | Periksa `paths.raw_dataset`, `dataset.train_dir/test_dir`, `dataset.csv_file`. |
| `Nama folder kelas tidak dikenali` | Tambahkan alias di `dataset.folder_aliases`. |
| `Dataset berubah sejak split dibuat` | Jalankan ulang `scripts/01_make_splits.py` lalu 02 dan 03. |
| Gagal memuat bobot ImageNet | Perlu internet pada run pertama; atau letakkan file bobot di `~/.keras/models/`. |
| `MemoryError` / RAM penuh | Kecilkan `wkelm.max_train_samples`, `split.subsample.*`, `features.batch_size`. |
| `File Haar cascade tidak ditemukan` | Gunakan `opencv-python<5` atau isi `haar_cascade_path`. |
| `Model belum dilatih` di aplikasi | Jalankan skrip 01 → 02 → 03. |
| Webcam tidak terbuka | Izin kamera / ubah `app.camera_index`; tutup aplikasi lain yang memakai kamera. |
| Gradio error argumen `stream` | Samakan versi Gradio (`pip install "gradio>=4.44"`) dan lihat `app/ui.py`. |
| Hasil berubah antar-run | Pastikan `--seed` sama; bobot ImageNet harus identik; TensorFlow GPU dapat sedikit non-deterministik. |
