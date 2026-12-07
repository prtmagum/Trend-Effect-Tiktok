# Progress Proyek — Efek Gestur Kamera ala iPhone / TikTok

**Tanggal:** 2026-12-07  
**Workspace:** `/home/prtmagum/Documents/efektiktok`  
**Stack:** Python 3.14 (`.venv`), OpenCV (`opencv-python 5.1.0`), MediaPipe (`mediapipe 1.3.0` + `hand_landmarker.task`), NumPy

---

## Ringkasan Pencapaian

- [x] **Analisis Referensi**
  - Mempelajari `REFERENSI/referensi 1.mp4` (implementasi Python OpenCV + MediaPipe Hand Landmarker + skeleton tangan + HUD).
  - Mempelajari `REFERENSI/referensi 2.mp4` (efek asli iPhone FaceTime Reactions: awan badai & hujan, hati 3D glossy melayang dari tangan, dan sinar laser neon).
- [x] **Setup Environment & Model**
  - Membuat virtual environment `.venv` dengan `opencv-python`, `mediapipe`, dan `numpy` (tercatat di `requirements.txt`).
  - Mengunduh model `models/hand_landmarker.task` (7.5 MB) dengan fallback auto-download di kode.
  - Membuat launcher `run.sh`.
- [x] **Deteksi Gestur 2 Tangan (`gestures.py`)**
  - Gestur utama (sesuai referensi):
    - 2 Jempol ke Bawah → `rain` (Hujan + Awan Badai)
    - 2 Tangan Bentuk Love → `love` (Hati 3D Melayang, melacak titik tengah tangan)
    - 2 Tangan Rock / Metal (`\m/`) → `laser` (Laser Disko Neon)
  - Gestur bonus ala iPhone:
    - 2 Jempol ke Atas → `fireworks` (Kembang Api)
    - 2 Tangan Peace (`V`) → `confetti` (Konfeti)
  - Dilengkapi `GestureTracker` dengan *hold confirmation* (`0.25s`), toleransi dropout singkat, dan *linger persistence* (`2.8s`) agar efek tetap berjalan mulus saat tangan diturunkan seperti di iPhone.
- [x] **Mesin Efek Visual Real-time (`effects.py`)**
  - **Hujan (`RainEffect`):** Awan badai volumetrik di bagian atas, hujan 3 lapis kedalaman dengan motion blur halus, color grading dingin/mendung, dan kilatan petir halus.
  - **Love (`LoveEffect`):** Sprite hati 3D glossy (shading Phong + specular highlight) yang menyebar dan melayang ke atas dari posisi tangan love.
  - **Laser Disko (`LaserEffect`):** Penggelapan ruangan + sinar laser neon menyapu **di belakang orangnya** menggunakan MediaPipe Selfie Segmenter (`models/selfie_segmenter.tflite`, aktif khusus saat mode laser/disko), lengkap dengan efek *neon rim-light* di pinggir bahu/rambut dan bokeh sparkle.
  - **Bonus:** `FireworksEffect` (kembang api dengan jejak cahaya & gravitasi) dan `ConfettiEffect` (konfeti berputar 3D).
- [x] **Aplikasi Utama & Dukungan DroidCam (`gesture_effects.py`)**
  - Mendukung kamera laptop (`/dev/video0`) dan **DroidCam dari HP** (`/dev/video2` — `Droidcam loopback video device`).
  - Opsi CLI: `--droidcam` (auto-deteksi DroidCam), `--camera <index|url>`, `--list-cameras`, `--rotate <0|90|180|270>`, `--landmarks`, `--no-hud`, `--no-mirror`, `--video`, `--output`.
  - Pintasan keyboard langsung: `C` (ganti kamera Laptop ↔ DroidCam), `T` (putar 90°), `L` (toggle skeleton tangan), `H` (toggle HUD), `M` (toggle mirror), `R` (rekam MP4 bersih tanpa HUD), `1`–`5` (tes manual efek), `0`/`Spasi` (matikan efek), `Q`/`ESC` (keluar).

---

## Hasil Pengujian & Verifikasi

- **Akurasi gestur pada `REFERENSI/referensi 2.mp4`:** Terdeteksi bersih tanpa *false positive* (`laser`, `love`, `rain` tepat pada segmen gestur masing-masing).
- **Performa render (960×540 CPU):**
  - `rain`: ~57 FPS
  - `love`: ~99 FPS
  - `laser` (di belakang orang + Selfie Segmenter): ~29.3 FPS di 640×480 (DroidCam/Webcam) / ~17 FPS di 960×540
  - `fireworks`: ~102 FPS
  - `confetti`: ~900+ FPS
- **Hardware kamera terverifikasi:**
  - `/dev/video0` (`Integrated Camera`): OK (`640×480`)
  - `/dev/video2` (`Droidcam loopback video device`): OK (`640×480 @ 30 FPS`), auto-deteksi `--droidcam` berjalan normal.

---

## Cara Menjalankan Cepat

```bash
# Pakai kamera laptop default
./run.sh

# Langsung pakai DroidCam dari HP
./run.sh --droidcam

# Cek daftar kamera terdeteksi
./run.sh --list-cameras

# Pakai DroidCam + tampilkan skeleton tangan
./run.sh --droidcam --landmarks
```

---

## Ide Pengembangan Selanjutnya (Opsional)

- [ ] Tambah efek suara / musik latar otomatis saat gestur aktif.
- [ ] Tambah efek gestur baru (misal: Balon melayang untuk 1 tangan Peace, Salju, atau Aura Api).
- [ ] Virtual camera output (`pyvirtualcam`) agar efek bisa dipakai langsung di Zoom / Discord / OBS.
