# Sistem Deteksi dan Segmentasi Kerusakan Jalan

Kode Tugas Akhir S1 Teknik Elektro, Telkom University, oleh Algifari Davingga.

Sistem mendeteksi dan mensegmentasi tiga jenis kerusakan jalan (Pothole, Crack, Patch) memakai model
YOLO26n-seg di Raspberry Pi 4B. Setiap temuan diberi koordinat GPS, lalu dikirim ke dashboard web.

## Alur sistem

Kamera atau video → deteksi dan segmentasi → filter area jalan, marka, dan bahu jalan → koordinat GPS → dashboard

Kalau internet terputus, data disimpan di antrean dan dikirim ulang saat koneksi kembali.

## Isi repositori

| Folder / file | Isi |
|---|---|
| `run.py` | Menjalankan server dan deteksi sekaligus |
| `src/config.py` | Semua pengaturan: ambang deteksi, kamera, GPS, server |
| `src/detect.py` | Program deteksi utama |
| `src/kamera.py`, `src/gps.py` | Pembacaan kamera dan modul GPS NEO-6M |
| `src/pengirim.py` | Pengiriman data dan antrean offline |
| `src/server.py`, `src/templates/` | Server Flask dan tampilan dashboard |
| `models/` | Model akhir (`best.pt`) dan versi NCNN untuk Raspberry Pi |
| `raspi/` | Panduan pemasangan, pengukuran FPS, dan uji lapangan |
| `kaggle/` | Notebook pelatihan; `training_run13_model_akhir.ipynb` menghasilkan model akhir |
| `dataset_kerja/` | Skrip pengolahan dataset dan evaluasi model |

Dataset dan video tidak disertakan. Skrip di `dataset_kerja/` membutuhkan dataset tersebut untuk dijalankan.

## Cara menjalankan

```bash
pip install -r requirements.txt
python run.py
```

Sebelum dijalankan, letakkan video uji di `videos/demo_jatim.mp4`. Dashboard dapat dibuka di http://localhost:5000.

Akun dashboard dan token diatur lewat environment variable `DASHBOARD_USER`, `DASHBOARD_PASSWORD`,
`SECRET_KEY`, dan `UPLOAD_TOKEN`. Nilai `UPLOAD_TOKEN` harus sama di Raspberry Pi dan server.

Untuk memakai kamera dan GPS asli di Raspberry Pi:

```bash
SUMBER_VIDEO=picamera GPS_MODE=serial python src/detect.py
```

Pemasangan di Raspberry Pi dijelaskan di [raspi/PANDUAN.md](raspi/PANDUAN.md).

## Hasil model akhir

Diuji pada 270 foto yang tidak dipakai saat pelatihan.

| Ukuran | Nilai |
|---|---|
| mAP50 deteksi (box) | 75,1% |
| mAP50 segmentasi (mask) | 74,0% |
| mAP50 mask Pothole | 88,3% |
| mAP50 mask Patch | 77,9% |
| mAP50 mask Crack | 55,9% |
