# Panduan Raspberry Pi 4B (headless, tanpa monitor)

Perangkat: Raspberry Pi 4 Model B 8GB, microSD 64GB, adaptor 5V 3A, heatsink/kipas.

## 1. Flash microSD (di laptop)
1. Install **Raspberry Pi Imager**.
2. Device: Raspberry Pi 4 → OS: **Raspberry Pi OS (64-bit) Lite** → pilih microSD.
3. Saat ditanya "apply OS customisation" → **Edit settings**:
   - hostname: `pijalan`, username + password (catat sendiri)
   - WiFi: nama + sandi WiFi/hotspot HP, negara `ID`
   - tab Services: **Enable SSH** (password authentication)
4. Write, lalu pasang microSD ke Pi dan nyalakan. Tunggu ±2 menit.

## 2. Masuk ke Pi dari laptop (WiFi yang sama)
```
ssh <username>@pijalan.local
```

## 3. Salin proyek ke Pi (jalankan di laptop, folder CODINGAN)
```
scp -r src models raspi requirements.txt videos/demo_jatim.mp4 <username>@pijalan.local:~/jalan/
```
Di Pi, pindahkan video ke `~/jalan/videos/demo_jatim.mp4`.

## 4. Install + export NCNN (di Pi, ±20-40 menit)
```
cd ~/jalan
bash raspi/setup_raspi.sh
```

## 5. Ukur FPS (di Pi)
```
source .venv/bin/activate
python raspi/ukur_fps.py
```
- Syarat model dipakai: **>= 2 FPS** (versi `_ncnn_model`).
- `throttled` harus `0x0`. Kalau bukan, Pi kepanasan atau adaptor kurang kuat.
- Hasil tersimpan di `hasil_uji/ukur_fps_pijalan.csv`.
- Kalau 640 kurang dari 2 FPS, ukur beberapa ukuran sekaligus:
  `python raspi/ukur_fps.py --imgsz 640 480 416` (NCNN tiap ukuran diexport otomatis ke `models/best_<ukuran>_ncnn_model`).
  Akurasi per ukuran ada di `hasil_uji/akurasi_per_ukuran.md`: **480 hampir sama dengan 640** (test 72.2 vs 72.6),
  416 turun ~2 poin. Laptop NCNN: 640 = 94 ms, 480 = 52 ms (1.8x lebih cepat).
  Kalau pilih 480: ubah `UKURAN_INPUT_MODEL = 480` di `src/config.py` dan pakai folder NCNN 480.
- Opsi gabungan 2 model (I+E, F1 piksel 85.7% di uji ADIL):
  `python raspi/ukur_fps.py models/best.pt models/best_runE.pt` → lihat baris **gabungan NCNN**
  (harus >= 2 FPS supaya layak dipakai). Laptop: I+E 105 ms (9.5 FPS, .pt).

Pembanding laptop (CPU x86, 20 frame): best.pt 66 ms (15 FPS), NCNN 151 ms. NCNN memang lambat di x86, tapi cepat di ARM.

## 6. Camera Module 3 Wide & GPS Neo-6M (ditambah 25-11-2026)
- Kamera: matikan Pi, pasang kabel FFC ke port **CAMERA** (kontak logam kabel menghadap ke kontak di konektor; di Pi 4 sisi biru menghadap port Ethernet/USB),
  nyalakan, cek `rpicam-hello --list-cameras` (harus muncul `imx708_wide`).
- Kode: `SUMBER_VIDEO=picamera` (variabel lingkungan) atau `--sumber picamera` di rekam_lapangan.py.
  Pengaturan di `src/config.py`: `KAMERA_RESOLUSI` 1280x720, `KAMERA_MODE_SENSOR` 2304x1296 (sudut 120° penuh + HDR), `KAMERA_HDR`.
- GPS: `python raspi/cek_gps.py` (status) — lihat docstring untuk pemasangan kabel & raspi-config.
- Deteksi + kirim memakai alat asli: `SUMBER_VIDEO=picamera GPS_MODE=serial python src/detect.py`
- Uji jalan: **raspi/PANDUAN_LAPANGAN.md**.
