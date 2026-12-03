# Panduan uji lapangan (motor + powerbank + hotspot HP)

Alat: Pi 4B + Camera Module 3 Wide + GPS Neo-6M + powerbank 5V 3A USB-C. Internet & kendali dari **hotspot HP**.
Setup awal Pi (flash, ssh, setup_raspi.sh, ukur FPS): lihat `PANDUAN.md`.

## 0. Sebelum berangkat (di rumah, 1x)
1. Raspberry Pi Imager: isi WiFi = **nama + sandi hotspot HP** (bisa ditambah WiFi rumah lewat `sudo nmtui`).
2. Di HP pasang aplikasi SSH (**Termius** / JuiceSSH). Host `pijalan.local` (kalau tidak ketemu: lihat IP Pi
   di menu hotspot HP → perangkat terhubung).
3. Di Pi: `sudo apt install -y tmux` → perekaman tetap jalan walau SSH di HP terputus.
4. Cek kamera: `rpicam-still -o tes.jpg` lalu salin ke laptop (`scp`) dan lihat — lensa bersih, fokus, arah kamera
   menangkap aspal 2–10 m di depan (bagian bawah frame = aspal, sesuai ROI 55–100 % tinggi frame).
   Lalu `python raspi/cek_roi.py tes.jpg` → pastikan kotak kuning ROI hanya berisi aspal (bukan stang, spion,
   rumput bahu jalan). Kalau perlu coba `--roi 0.25 0.55 0.75 1.0` dan salin angkanya ke `ROI` di `src/config.py`.
   ROI yang lebih sempit = alarm palsu bahu jalan berkurang (masalah lama Run 13).
5. Cek GPS di luar rumah: `python raspi/cek_gps.py` → tunggu `fix YA`, satelit ≥ 6, HDOP < 2.
6. Cek FPS dengan kamera asli (30 detik):
   `python raspi/rekam_lapangan.py --skenario tes_rumah --sumber picamera --gps serial --durasi 30`
   lalu `python raspi/olah_lapangan.py hasil_uji/lapangan/*tes_rumah*` → FPS harus ≥ 2.

## 1. Di lokasi (tiap ruas)
```
ssh <user>@pijalan.local          # dari HP
tmux new -s uji                   # kalau SSH putus: ssh lagi lalu  tmux attach -t uji
cd ~/jalan && source .venv/bin/activate
python raspi/cek_gps.py           # tunggu fix (Ctrl+C kalau sudah fix)
```
**Error GPS (titik acuan, 3–5 titik):** berhenti di titik yang mudah dikenali di Google Maps (ujung jembatan, tiang, pojok
gang), lalu:
```
python raspi/cek_gps.py --diam 60 --acuan=-7.xxxxx,112.xxxxx --nama jembatan1
```
Koordinat acuan diambil nanti/di tempat dari Google Maps (tekan lama titiknya → salin koordinat). Hasil ke `hasil_uji/gps/akurasi_gps.csv`.

**Rekam ruas** (dibonceng teman, kecepatan stabil):
```
python raspi/rekam_lapangan.py --skenario ruas1_30kmj --sumber picamera --gps serial --kirim
```
- Ctrl+C di akhir ruas. Ulangi ruas yang SAMA dengan `--skenario ruas1_50kmj` (permintaan dospem: 30 vs 50 km/jam).
- `--kirim` = sekaligus uji kirim ke dashboard. Dua pilihan server:
  (a) **server di Pi sendiri** (paling simpel): jendela tmux kedua `python src/server.py`, dashboard dibuka dari HP di
  `http://pijalan.local:5000`; (b) **server di laptop** yang ikut terhubung ke hotspot HP:
  `API_URL=http://<IP laptop>:5000/upload python raspi/rekam_lapangan.py ... --kirim`.
- Tambah `--video` kalau microSD lega (±1 GB per 10 menit) → bisa diuji ulang di laptop dengan model lain.
- Kalau FPS kurang: tambah `--conf 0.5` (bawaan) dan pakai NCNN 480 (`UKURAN_INPUT_MODEL = 480`).

## 2. Pulang → salin & olah di laptop
```
scp -r <user>@pijalan.local:~/jalan/hasil_uji/lapangan  hasil_uji/
scp <user>@pijalan.local:~/jalan/hasil_uji/gps/akurasi_gps.csv  hasil_uji/gps/
python raspi/olah_lapangan.py hasil_uji/lapangan/*
```
Lalu isi `penilaian.csv` di tiap folder (buka gambar `deteksi/*_anotasi.jpg` dan `sampel/*.jpg`):
- `deteksi_benar` = jumlah kotak yang memang kerusakan, `deteksi_salah` = kotak di benda lain (bahu jalan, marka, bayangan),
- `kerusakan_terlewat` = kerusakan jelas terlihat tapi tidak diberi kotak.
Cukup 50–100 baris per skenario. Jalankan lagi `olah_lapangan.py` → **precision & recall lapangan** muncul di
`ringkasan.md` dan `hasil_uji/lapangan/BANDING_SKENARIO.md`.

## 3. Angka Bab 4 yang dihasilkan
| Parameter | Sumber |
|---|---|
| FPS & waktu inferensi di Pi (lapangan) | ringkasan.md / BANDING_SKENARIO.md |
| Suhu CPU & throttling (powerbank) | ringkasan.md (suhu maks, throttled) |
| Precision / recall lapangan | penilaian.csv → ringkasan.md |
| Pengaruh kecepatan 30 vs 50 km/jam | BANDING_SKENARIO.md (m/frame, temuan, P/R) |
| Error GPS (m) | hasil_uji/gps/akurasi_gps.csv |
| Keberhasilan & latensi kirim ke dashboard | info.json (terkirim/gagal) + output/log_deteksi_edge.csv |
| Peta jalur + titik kerusakan | peta.html / jalur.geojson (gambar Bab 4) |

## Keselamatan
Jangan mengoperasikan HP/laptop sambil menyetir. Pengemudi fokus, pembonceng yang memegang HP. Uji di jalan sepi, siang hari.
