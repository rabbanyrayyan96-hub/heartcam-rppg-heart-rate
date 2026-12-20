<div align="center">

# HeartCam: Estimasi Detak Jantung Tanpa Sentuh Berbasis rPPG & OpenCV

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1%20DNN%20YuNet-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Methods](https://img.shields.io/badge/rPPG-Green%20%7C%20CHROM%20%7C%20POS-16a34a)](#perbandingan-3-metode-klasik-rppg)
[![Dataset](https://img.shields.io/badge/Validated-UBFC--rPPG%20(96.42%25)-2563eb)](#hasil-evaluasi-riil-ubfc-rppg)

**Sistem Computer Vision non-kontak untuk mengestimasi detak jantung (BPM) dari video wajah (webcam / file video) menggunakan *Remote Photoplethysmography (rPPG)* dan perbandingan 3 metode klasik: Green, CHROM, dan POS.**

</div>

---

## Demo Output Program (`demo/`)

> **Preview langsung di bawah ini** adalah rekaman hasil eksekusi HeartCam pada video **UBFC-rPPG**, menampilkan deteksi wajah **YuNet** (kotak biru), **3 ROI kulit** (dahi, pipi kiri, pipi kanan — kotak hijau), estimasi **BPM real-time** ketiga metode, serta **Live rPPG Waveform HUD**.

<div align="center">
  <img src="demo/heartcam_demo.gif" alt="HeartCam Real-Time rPPG Demo" width="640" />
  <br />
  <sub>
    <b>Folder Demo:</b>
    <a href="demo/"><code>demo/</code></a>
  </sub>
</div>

---

## Flowchart Arsitektur & Pipeline Sistem

```mermaid
flowchart TD
    A["Input Video<br/>(Webcam Laptop / File Video / UBFC-rPPG vid.avi)"] --> B["Preprocessing: Deteksi Wajah<br/>OpenCV DNN YuNet (face_detection_yunet_2023mar.onnx)"]
    B --> C["Lokalisasi 3 ROI Kulit<br/>Dahi, Pipi Kiri, Pipi Kanan"]
    C --> D["Spatial Averaging<br/>Rata-rata Piksel ROI -> Deret Waktu RGB (10 detik)"]

    D --> E1["Metode GREEN<br/>Kanal Hijau G(t)"]
    D --> E2["Metode CHROM<br/>Proyeksi Krominans X - aY"]
    D --> E3["Metode POS<br/>Plane-Orthogonal-to-Skin (window 1.6s)"]

    E1 --> F["Linear Detrending<br/>Hilangkan DC Offset & Drift Cahaya"]
    E2 --> F
    E3 --> F

    F --> G["Butterworth Bandpass Filter<br/>Orde-3, 0.7 - 4.0 Hz (42 - 240 BPM)"]
    G --> H["Hann-Windowed FFT<br/>Cari Frekuensi Puncak f_peak"]
    H --> I["Estimasi Detak Jantung<br/>BPM = f_peak x 60 (+ Median Smoothing)"]

    I --> J1["Demo Real-Time (main_demo.py)<br/>Overlay ROI, 3 BPM Live, Waveform HUD"]
    I --> J2["Evaluasi Kuantitatif (evaluate.py)<br/>MAE, RMSE, Pearson r vs Oximeter"]
```

---

## Prinsip Kerja rPPG & 3 Metode Klasik

Setiap kali jantung berdetak, volume darah pada pembuluh kapiler di bawah kulit wajah berubah secara periodik. Perubahan ini memodulasi penyerapan cahaya oleh **hemoglobin** (paling kuat pada spektrum hijau), menghasilkan fluktuasi warna kulit yang sangat halus namun terekam oleh kamera RGB.

### Perbandingan 3 Metode Klasik rPPG

| Metode | Prinsip & Rumus Singkat | Kelebihan | Keterbatasan |
| :--- | :--- | :--- | :--- |
| **Green** *(Baseline)* | $S_{\text{Green}}(t) = G(t)$ | Sangat ringan & cepat | Rentan terhadap perubahan cahaya ruangan (*flicker*) dan gerakan kepala |
| **CHROM** *(De Haan & Jeanne, 2013)* | $X = 3\tilde{R} - 2\tilde{G},\; Y = 1.5\tilde{R} + \tilde{G} - 1.5\tilde{B}$<br>$S_{\text{CHROM}} = X_f - \alpha Y_f$ | Meredam pantulan cahaya spekular & artefak gerak ringan | Bobot warna kulit bersifat tetap |
| **POS** *(Wang et al., 2017)* | $S_1 = \tilde{G} - \tilde{B},\; S_2 = \tilde{G} + \tilde{B} - 2\tilde{R}$<br>$H = S_1 + \alpha S_2$ *(overlap-add 1.6 s)* | Proyeksi ortogonal $90^\circ$ terhadap arah warna kulit; **paling stabil & akurat** | Sedikit lebih berat komputasinya dibanding Green |

### Pemrosesan Sinyal ke BPM (`src/signal_processing.py`)
1. **Linear Detrending**: Menghilangkan *DC offset* (~120–140) dan pergeseran pencahayaan lambat.
2. **Butterworth Bandpass Filter (orde 3, `0.7–4.0 Hz`)**: Membuang frekuensi di luar rentang fisiologis detak jantung manusia (**42–240 BPM**).
3. **Hann-Windowed FFT**: Meredam *spectral leakage* lalu mencari frekuensi puncak ($f_{\text{peak}}$) untuk dikonversi menjadi $\text{BPM} = f_{\text{peak}} \times 60$.

---

## Visualisasi Before–After (Citra Mentah → Amplitudo Bersih)

Transformasi nyata pada segmen menantang **UBFC-rPPG** (`26–36 detik`, *Ground Truth* oksimeter `71.1 BPM`), di mana terjadi lonjakan gangguan pada detik `28.5–30.5`:

<div align="center">
  <img src="outputs/before_after_pipeline.png" alt="Before-After Pipeline HeartCam" width="820" />
  <br />
  <sub><b>Gambar 1.</b> Transformasi <i>Before–After</i> dari frame mentah BGR → deteksi YuNet & 3 ROI kulit → sinyal mentah → gelombang rPPG POS bersih.</sub>
</div>

<br />

<div align="center">
  <img src="outputs/before_after_methods.png" alt="Before-After Perbandingan 3 Metode" width="820" />
  <br />
  <sub><b>Gambar 2.</b> Perbandingan <i>Before vs After Filter</i>: gangguan di detik 28.5–30.5 membuat GREEN meleset ke 119.9 BPM, sementara CHROM dan POS tetap stabil.</sub>
</div>

---

## Hasil Evaluasi Riil UBFC-rPPG

Pengujian objektif dijalankan pada video **UBFC-rPPG (UBFC-1)** berdurasi 42.8 detik (`1.226 frame @ 28.67 FPS`, 17 jendela geser 10 detik dengan *step* 2 detik) terhadap *ground truth* pulse oximeter (`gtdump.xmp`):

| Metode | MAE (BPM) ↓ | RMSE (BPM) ↓ | Akurasi (%) ↑ | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| **GREEN** *(Baseline)* | 7.25 | 14.74 | 90.03% | Mengalami lonjakan *outlier* hingga 101.9 & 119.9 BPM |
| **CHROM** | 2.69 | 4.01 | 96.32% | Stabil dan jauh menekan galat dibanding Green |
| **POS** | **2.61** | **3.96** | **96.42%** | **Performa terbaik** — error MAE & RMSE paling rendah |

<div align="center">
  <img src="outputs/evaluation/eval_ubfc_metrics_bar.png" alt="Evaluasi MAE RMSE UBFC-rPPG" width="820" />
  <br /><br />
  <img src="outputs/evaluation/eval_ubfc_per_sample.png" alt="Perbandingan BPM per Window UBFC-rPPG" width="820" />
</div>

---

## Struktur Proyek

```text
heartcam-rppg-heart-rate/
├── demo/                           # GIF contoh demo output program
│   └── heartcam_demo.gif           # Preview animasi otomatis di README
├── src/                            # Kode sumber modular pipeline rPPG
│   ├── face_roi.py                 # Deteksi wajah (OpenCV DNN YuNet) & ekstraksi 3 ROI kulit
│   ├── rppg_methods.py             # Implementasi algoritma Green, CHROM, dan POS
│   ├── signal_processing.py        # Linear Detrending, Butterworth Bandpass (0.7–4.0 Hz), Hann-FFT
│   ├── main_demo.py                # Demo webcam & video (smoothing BPM, live waveform HUD, switch 1/2/3/4)
│   ├── evaluate.py                 # Evaluasi kuantitatif (UBFC-1/2, Custom Oximeter CSV) & generator grafik
│   ├── generate_before_after.py    # Generator gambar Before–After pipeline & perbandingan 3 metode
│   └── record_demo.py              # Script perekam output demo (menghasilkan .mp4 & .gif ke demo/)
├── models/                         # Pretrained OpenCV DNN YuNet (face_detection_yunet_2023mar.onnx)
├── outputs/                        # Grafik analisis sinyal, Before–After, & hasil evaluasi UBFC-rPPG
├── journal/                        # Laporan IEEE & teks presentasi (paper referensi tidak disertakan karena hak cipta)
├── spesifikasi/                    # Spesifikasi topik, judul, dan keterangan proyek
├── requirements.txt                # Daftar dependensi Python
└── working_path.md                 # Panduan langkah pengerjaan (step-by-step)
```

---

## Instalasi & Cara Menjalankan

### 1. Setup Virtual Environment
```bash
git clone https://github.com/rabbanyrayyan96-hub/heartcam-rppg-heart-rate.git
cd heartcam-rppg-heart-rate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Demo Webcam Laptop & Video Lain
```bash
source .venv/bin/activate

# Webcam laptop (kamera default 0) — 3 metode sekaligus + Live Waveform HUD
python -m src.main_demo --source 0 --method all

# Webcam laptop 1 metode spesifik (green / chrom / pos)
python -m src.main_demo --source 0 --method pos

# Webcam eksternal (USB camera index 1)
python -m src.main_demo --source 1 --method all

# Webcam laptop dengan durasi otomatis (contoh 20 detik, lalu simpan grafik)
python -m src.main_demo --source 0 --method all --duration 20

# File video lain (.mp4 / .avi / .mkv) dengan preview window
python -m src.main_demo --source path/to/video.mp4 --method all

# File video lain tanpa menampilkan window (headless, langsung simpan grafik)
python -m src.main_demo --source path/to/video.mp4 --method all --no-display
```

**Kontrol keyboard saat window berjalan:**
- `1` = Green · `2` = CHROM · `3` = POS · `4` = All (3 metode sekaligus)
- `s` = simpan snapshot ROI & grafik analisis ke `outputs/`
- `q` = keluar (otomatis menyimpan hasil terakhir)

### 3. Evaluasi Dataset UBFC-rPPG & Uji Mandiri Oximeter
Taruh folder dataset UBFC-rPPG (`vid.avi` + `gtdump.xmp` / `ground_truth.txt`) di `data/UBFC-rPPG/` (folder `data/` diabaikan oleh `.gitignore`):

```bash
source .venv/bin/activate

# 1. Evaluasi UBFC-rPPG dengan preview window (lihat kotak deteksi wajah & ROI)
python -m src.evaluate --mode ubfc --data-dir data/UBFC-rPPG --show

# 2. Putar video UBFC-rPPG di demo interaktif (Live BPM Green/CHROM/POS + Waveform HUD)
python -m src.main_demo --source data/UBFC-rPPG/vid.avi --method all

# 3. Evaluasi UBFC-rPPG cepat tanpa menampilkan window (headless)
python -m src.evaluate --mode ubfc --data-dir data/UBFC-rPPG

# 4. Uji mandiri dengan video webcam + CSV pembanding pulse oximeter (video,bpm_oximeter,scenario)
python -m src.evaluate --mode custom --data-dir data/custom --labels data/custom/labels.csv --show
```

---

## Referensi Utama

1. C. Álvarez Casado et al., *"Design, Implementation and Evaluation of a Real-Time Remote Photoplethysmography (rPPG) Acquisition System for Non-Invasive Vital Sign Monitoring,"* arXiv:2508.18787v2, 2026.
2. D. Di Lernia et al., *"Remote photoplethysmography (rPPG) in the wild: Remote heart rate imaging via online webcams,"* Behavior Research Methods, 2024.
3. H. Pratikno et al., *"Deteksi Detak Jantung Menggunakan Remote Photoplethysmograph dengan Perubahan Jarak dan Jenis Kamera Secara Dinamis,"* JTIIK, 2024.
4. F. Nasrudien et al., *"Sistem Pengukuran Detak Jantung Berbasis Visual Menggunakan Plane Orthogonal to Skin dan Peak Detection,"* BITS, 2022.
5. W. Wang et al., *"Algorithmic Principles of Remote PPG,"* IEEE Trans. Biomed. Eng., 2017 (POS).
6. G. de Haan & V. Jeanne, *"Robust Pulse Rate From Chrominance-Based rPPG,"* IEEE Trans. Biomed. Eng., 2013 (CHROM).

---

## Tim Penyusun
**Teknik Robotika dan Kecerdasan Buatan — Fakultas Teknologi Maju dan Multidisiplin, Universitas Airlangga**
- M. Fathir Rabbany     163241035
- Rayyan Rabbani Basith 163241073
- Ahmad Naufal Arif     163241060
- Dana Maulana Pratama  163241069
