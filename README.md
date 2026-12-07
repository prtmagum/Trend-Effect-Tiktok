# Panduan Instalasi & Cara Menjalankan (`TUTOR.md`)

Proyek ini adalah aplikasi Python untuk membuat **efek gestur tangan real-time ala iPhone FaceTime Reactions / tren TikTok** menggunakan kamera laptop maupun kamera HP (via **DroidCam**), dibangun dengan **OpenCV** dan **MediaPipe Hand Landmarker**.

---

## 1. Prasyarat

- **Python 3.10+** (disarankan Python 3.10 – 3.14)
- **Webcam laptop** atau **HP + aplikasi DroidCam**
- **Koneksi internet** (hanya saat instalasi paket & unduh otomatis model `hand_landmarker.task` pertama kali, ~7.5 MB)

---

## 2. Struktur Proyek

```text
.
├── gesture_effects.py   # Program utama (kamera, MediaPipe, HUD, rekaman MP4)
├── gestures.py          # Deteksi gestur 2 tangan + hold & linger smoothing
├── effects.py           # Mesin efek visual (Hujan, Love 3D, Laser, Kembang Api, Konfeti)
├── requirements.txt     # Daftar library Python yang dibutuhkan
├── run.sh               # Launcher cepat untuk Linux / macOS
├── models/
│   └── hand_landmarker.task  # Model MediaPipe (otomatis terunduh jika belum ada)
└── TUTOR.md             # Panduan ini
```

---

## 3. Langkah Instalasi

### Langkah 1 — Clone Repository
```bash
git clone https://github.com/prtmagum/Trend-Effect-Tiktok.git
cd Trend-Effect-Tiktok
```

### Langkah 2 — Buat Virtual Environment (`.venv`)

**Linux / macOS:**
```bash
python3 -m venv .venv
```

**Windows (PowerShell / CMD):**
```powershell
python -m venv .venv
```

### Langkah 3 — Aktifkan Virtual Environment

- **Linux / macOS (Bash / Zsh):**
  ```bash
  source .venv/bin/activate
  ```
- **Linux (Fish):**
  ```fish
  source .venv/bin/activate.fish
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### Langkah 4 — Install Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Catatan Linux:** Jika muncul error `Can not perform a '--user' install`, jalankan dengan:
> ```bash
> PIP_USER=0 pip install -r requirements.txt
> ```

---

## 4. Cara Menjalankan Program

### A. Menggunakan Kamera Laptop (Default)

**Linux / macOS:**
```bash
chmod +x run.sh
./run.sh
```
*(atau dengan virtual environment aktif: `python gesture_effects.py`)*

**Windows:**
```powershell
python gesture_effects.py
```

> Saat dijalankan pertama kali, jika file `models/hand_landmarker.task` belum ada, program akan otomatis mengunduhnya dari Google MediaPipe Storage.

---

### B. Menggunakan Kamera HP via DroidCam

Pastikan aplikasi **DroidCam** sudah terpasang di HP dan **DroidCam Client** di laptop/PC sudah terhubung (`Connected`).

1. **Cara otomatis (Linux — auto-deteksi `/dev/video*` DroidCam):**
   ```bash
   ./run.sh --droidcam
   ```
2. **Cek daftar kamera & pilih manual pakai nomor index (Linux):**
   ```bash
   ./run.sh --list-cameras
   # Contoh output: --camera 2 : /dev/video2 (Droidcam loopback video device)
   ./run.sh --camera 2
   ```
3. **Cara langsung via URL WiFi DroidCam (berjalan di Linux, Windows, & macOS):**
   Lihat IP yang tampil di aplikasi DroidCam HP (misal `192.168.1.10:4747`), lalu jalankan:
   ```bash
   python gesture_effects.py --camera http://192.168.1.10:4747/video
   ```
4. **Jika tampilan kamera HP miring:**
   Tekan tombol **`T`** saat aplikasi berjalan untuk memutar 90°, atau tambahkan argumen `--rotate 90` / `--rotate 270`:
   ```bash
   ./run.sh --droidcam --rotate 90
   ```

---

### C. Opsi Tambahan (CLI Flags)

| Perintah | Fungsi |
| :--- | :--- |
| `python gesture_effects.py --landmarks` | Tampilkan garis skeleton tangan sejak awal |
| `python gesture_effects.py --no-hud` | Sembunyikan teks panduan (tampilan bersih seperti iPhone) |
| `python gesture_effects.py --no-mirror` | Matikan efek cermin (*mirror*) kamera |
| `python gesture_effects.py --width 1280 --height 720` | Minta resolusi kamera lebih tinggi (jika didukung webcam) |
| `python gesture_effects.py --video input.mp4 --output hasil.mp4` | Terapkan efek gestur ke file video yang sudah direkam |

---

## 5. Daftar Gestur Tangan & Efek

Tahan gestur dengan **2 tangan** sekitar **0.3 detik** sampai efek aktif (efek akan tetap berlanjut ~3 detik meski tangan diturunkan):

| Gestur (2 Tangan) | Efek yang Muncul |
| :--- | :--- |
| **2 Jempol ke Bawah** | Hujan Deras + Awan Badai + Kilatan Petir Halus |
| **Tangan Bentuk Love (Hati)** | Hati 3D Glossy Melayang dari Tengah Tangan |
| **2 Tangan Rock / Metal (`\m/`)** | Laser Disko Neon + Ruangan Gelap + Sparkle |
| **2 Jempol ke Atas** *(Bonus)* | Kembang Api (*Fireworks*) |
| **2 Tangan Peace (`V`)** *(Bonus)* | Konfeti 3D (*Confetti*) |

---

## 6. Kontrol Keyboard Saat Aplikasi Berjalan

| Tombol | Fungsi |
| :--- | :--- |
| `C` | Ganti kamera langsung (Kamera Laptop ↔ DroidCam) |
| `T` | Putar orientasi kamera 90° searah jarum jam |
| `L` | Nyalakan / matikan garis skeleton tangan |
| `H` | Sembunyikan / tampilkan teks panduan (HUD) |
| `M` | Nyalakan / matikan mirror kamera |
| `R` | Mulai / berhenti rekam video ke `rekaman_YYYYMMDD_HHMMSS.mp4` (bersih tanpa HUD) |
| `1` – `5` | Tes efek manual (`1` Hujan, `2` Love, `3` Laser, `4` Kembang Api, `5` Konfeti) |
| `0` / `Spasi` | Matikan efek yang sedang aktif |
| `Q` / `ESC` | Keluar dari aplikasi |

---

## 7. Troubleshooting

- **`Gagal membuka kamera`**
  - Pastikan webcam tidak sedang dipakai aplikasi lain (Zoom, Browser, OBS, dll.).
  - Coba ganti nomor kamera dengan `--camera 1` atau `--camera 2`, atau cek via `--list-cameras`.
- **Gestur kurang sensitif / tidak terdeteksi**
  - Pastikan pencahayaan ruangan cukup terang dan **kedua tangan** masuk penuh ke dalam frame kamera.
  - Tekan `L` untuk melihat garis skeleton tangan dan memastikan kedua tangan terbaca oleh MediaPipe.
- **Kamera DroidCam miring / terbalik**
  - Tekan tombol `T` beberapa kali hingga orientasi sesuai, dan tekan `M` untuk mengatur mirror.
