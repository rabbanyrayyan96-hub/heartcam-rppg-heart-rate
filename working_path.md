# Working Path Step-by-Step: Proyek HeartCam (rPPG)

Panduan pengerjaan bertahap untuk proyek **HeartCam: Estimasi Detak Jantung Tanpa Sentuh dari Video Wajah Menggunakan rPPG Berbasis OpenCV**, dibagi menjadi **Target Malam Ini (untuk Presentasi Progres Besok)** dan **Tahap Lanjutan**.

---

## Ringkasan Target Presentasi Progres Besok

Untuk presentasi progres besok, kamu tidak perlu menyelesaikan semua evaluasi dataset UBFC-rPPG sekaligus. Target realistis yang sudah kuat untuk dipresentasikan:
1. **Environment & struktur kode siap** (`.venv` terinstall library utama + struktur folder `src/`).
2. **Deteksi wajah & ROI (dahi/pipi) berjalan** di OpenCV (via webcam atau video uji).
3. **Ekstraksi sinyal RGB mentah & 1 metode awal (Green)** berhasil diplot + estimasi BPM dasar via Bandpass Filter & FFT.
4. **Slide/poin presentasi**: Latar belakang, rangkuman 4 jurnal di `journal/`, arsitektur pipeline (Green vs CHROM vs POS), serta demo/screenshot hasil awal ROI & grafik sinyal.

---

## Fase A — Target Pengerjaan Malam Ini (Prioritas Presentasi)

### Step 1: Setup Environment & Struktur Proyek
- **Tujuan**: Menyiapkan library Python dan struktur folder kode yang rapi.
- **Langkah**:
  1. Aktifkan `.venv` dan install dependensi inti:
     ```bash
     source .venv/bin/activate
     pip install opencv-python numpy scipy matplotlib
     pip freeze > requirements.txt
     ```
  2. Buat struktur folder kode:
     ```text
     src/
     ├── face_roi.py          # Deteksi wajah & ekstraksi ROI (dahi/pipi)
     ├── rppg_methods.py      # Implementasi Green, CHROM, POS
     ├── signal_processing.py # Detrending, Bandpass Filter, FFT -> BPM
     └── main_demo.py         # Script uji coba webcam / video
     ```
- **Output**: `.venv` siap pakai, `requirements.txt` terbuat, kerangka folder `src/` ada.

### Step 2: Deteksi Wajah & Ekstraksi ROI (`src/face_roi.py`)
- **Tujuan**: Mengambil area kulit wajah (dahi dan/atau pipi) secara stabil dari setiap frame video.
- **Langkah**:
  1. Gunakan OpenCV (`cv2.CascadeClassifier` Haar Cascade atau OpenCV DNN face detector) untuk mendeteksi bounding box wajah `(x, y, w, h)`.
  2. Tentukan koordinat ROI relatif terhadap bounding box wajah (misal: dahi di bagian atas-tengah wajah, pipi kiri/kanan di bagian tengah-bawah) agar terhindar dari rambut, mata, dan mulut.
  3. Hitung rata-rata intensitas kanal **R, G, B** pada piksel ROI di setiap frame, lalu simpan ke buffer temporal `(r_mean, g_mean, b_mean)`.
- **Output**: Window video menampilkan bounding box wajah + kotak ROI (dahi/pipi) dan mencetak/menyimpan nilai rata-rata RGB per frame.

### Step 3: Pemrosesan Sinyal Dasar (`src/signal_processing.py`)
- **Tujuan**: Mengubah deret waktu sinyal mentah menjadi estimasi detak jantung (**BPM**).
- **Langkah**:
  1. Kumpulkan buffer sinyal dalam *sliding window* (misal 10 detik, pada 30 fps = 300 frame).
  2. Lakukan *detrending* / normalisasi sinyal (`signal - mean(signal)`).
  3. Terapkan **Bandpass Filter** (Butterworth orde 3–4 menggunakan `scipy.signal.butter` & `filtfilt`) dengan cutoff **0.7 Hz – 4.0 Hz** (setara **42 – 240 BPM**).
  4. Hitung **FFT** (`np.fft.rfft` & `np.fft.rfftfreq`) pada sinyal terfilter, cari frekuensi dengan amplitudo puncak di rentang 0.7–4.0 Hz, lalu konversi: `BPM = freq_peak * 60`.
- **Output**: Fungsi `estimate_bpm(signal, fps)` yang mengembalikan nilai BPM + spektrum frekuensi.

### Step 4: Implementasi Metode Baseline **Green** (`src/rppg_methods.py` & `src/main_demo.py`)
- **Tujuan**: Mendapatkan *end-to-end prototype* pertama yang bisa langsung didemokan besok.
- **Langkah**:
  1. Ambil sinyal kanal hijau (`G`) dari ROI hasil Step 2.
  2. Masukkan ke pipeline Step 3 untuk mendapatkan nilai BPM.
  3. Tampilkan overlay teks **BPM** pada video OpenCV dan simpan grafik sinyal mentah vs sinyal terfilter (menggunakan `matplotlib`) sebagai bukti visual untuk presentasi.
- **Output**: Demo awal HeartCam berjalan *real-time* (atau pada video sample) dengan tampilan ROI, grafik sinyal, dan estimasi BPM.

---

## Fase B — Lanjutan Setelah Presentasi Progres

### Step 5: Implementasi Metode **CHROM** & **POS** (`src/rppg_methods.py`)
- **Tujuan**: Membuat estimasi detak jantung tahan terhadap perubahan pencahayaan dan gerakan ringan.
- **Langkah**:
  1. **CHROM** (*Chrominance-based rPPG*): Normalisasi RGB temporal lalu hitung sinyal proyeksi krominans `X = 3R - 2G` dan `Y = 1.5R + G - 1.5B`, gabungkan dengan rasio standar deviasi `S = X - alpha * Y`.
  2. **POS** (*Plane-Orthogonal-to-Skin*): Normalisasi RGB dalam window temporal, proyeksikan ke bidang ortogonal kulit `S1 = G - B`, `S2 = G + B - 2R`, lalu gabungkan `H = S1 + alpha * S2`.
  3. Pastikan ketiga metode (**Green**, **CHROM**, **POS**) memiliki antarmuka fungsi yang seragam agar mudah dibandingkan.

### Step 6: Persiapan & Validasi Dataset **UBFC-rPPG**
- **Tujuan**: Mengukur akurasi ketiga metode secara objektif terhadap *ground truth*.
- **Langkah**:
  1. Unduh/siapkan dataset **UBFC-rPPG** (folder subjek berisi `vid.avi` dan `ground_truth.txt`).
  2. Buat script evaluasi (`src/evaluate_ubfc.py`) untuk menjalankan Green, CHROM, dan POS pada seluruh subjek dataset.
  3. Hitung metrik evaluasi: **MAE** (*Mean Absolute Error*), **RMSE** (*Root Mean Square Error*), dan **Pearson Correlation ($r$)** terhadap BPM *ground truth*.
  4. Buat tabel & grafik perbandingan performa ketiga metode.

### Step 7: Penyempurnaan Demo Real-Time & Dokumentasi Akhir
- **Tujuan**: Menyajikan aplikasi demo yang stabil, ringan di laptop standar, dan terdokumentasi lengkap.
- **Langkah**:
  1. Tambahkan pilihan switch metode (`Green` / `CHROM` / `POS`) pada demo webcam *real-time* + plot grafik sinyal *live*.
  2. Optimasi FPS agar tetap ringan di laptop standar.
  3. Finalisasi `README.md`, laporan akhir, dan bahan presentasi final.