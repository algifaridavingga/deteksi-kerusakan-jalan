"""
Pengaturan sistem deteksi kerusakan jalan.
Semua angka yang bisa diubah dikumpulkan di sini supaya mudah dicari dan dijelaskan.
"""
import os
import platform

# ==================== LOKASI FILE ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
UKURAN_INPUT_MODEL = 640   # imgsz inferensi; 640 = ringan untuk Raspberry Pi (jangan ikut imgsz training)
                           # cadangan kalau < 2 FPS di Pi: 480 (akurasi hampir sama, hasil_uji/akurasi_per_ukuran.md)

# Di Raspberry Pi (CPU ARM) format NCNN ~2x lebih cepat dari .pt, jadi otomatis dipakai kalau foldernya ada.
# NCNN dibekukan pada satu ukuran: 640 -> models/best_ncnn_model, ukuran lain -> models/best_<ukuran>_ncnn_model
# (dibuat oleh raspi/setup_raspi.sh atau raspi/ukur_fps.py --imgsz ...). Di laptop x86 tetap pakai best.pt.
_NCNN = os.path.join(BASE_DIR, "models", "best_ncnn_model" if UKURAN_INPUT_MODEL == 640
                     else f"best_{UKURAN_INPUT_MODEL}_ncnn_model")
if platform.machine() in ("aarch64", "armv7l") and os.path.isdir(_NCNN):
    MODEL_PATH = _NCNN
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "video.mp4")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FOLDER_GAMBAR = os.path.join(OUTPUT_DIR, "gambar")
FILE_JSON = os.path.join(OUTPUT_DIR, "data_deteksi.json")
FILE_EXCEL = os.path.join(OUTPUT_DIR, "log_pengukuran_jalan.xlsx")

# File di sisi edge (Raspberry Pi) - bisa dibuka dengan Excel
FILE_ANTREAN = os.path.join(OUTPUT_DIR, "antrean_kirim.jsonl")      # data yang belum terkirim
FILE_LOG_DETEKSI = os.path.join(OUTPUT_DIR, "log_deteksi_edge.csv")  # semua deteksi + status kirim
FILE_LOG_KINERJA = os.path.join(OUTPUT_DIR, "log_kinerja.csv")       # FPS & waktu inferensi

# ==================== SERVER ====================
SERVER_PORT = 5000
# Alamat server penerima. Bawaan = server di perangkat yang sama (Pi menjalankan dashboard sendiri,
# dibuka dari HP lewat http://pijalan.local:5000). Uji lewat hotspot ke laptop: API_URL=http://<IP laptop>:5000/upload
API_URL = os.environ.get("API_URL", f"http://127.0.0.1:{SERVER_PORT}/upload")
SECRET_KEY = os.environ.get("SECRET_KEY", "ganti-kunci-ini")

# Token yang wajib dikirim perangkat edge ke /upload (header X-Token).
# Harus sama di Raspberry Pi dan server. Ganti sebelum server dibuat online.
UPLOAD_TOKEN = os.environ.get("UPLOAD_TOKEN", "ganti-token-ini")

# Kelas yang diterima server (harus sama dengan nama kelas di models/best.pt)
KELAS_MODEL = ["Pothole", "Crack", "Patch"]

# Akun login dashboard (username: password)
AKUN_PENGGUNA = {
    os.environ.get("DASHBOARD_USER", "admin"): os.environ.get("DASHBOARD_PASSWORD", "ganti-sandi-ini"),
}

# ==================== DETEKSI ====================
CONF_MINIMAL = 0.5        # deteksi di bawah nilai ini tidak dikirim ke server (0.3 -> 0.5: kurangi salah deteksi)
JEDA_KIRIM_DETIK = 1.0    # jeda minimal antar pengiriman untuk kelas yang sama
LEBAR_GAMBAR_KIRIM = 960  # gambar diperkecil sebelum dikirim agar hemat bandwidth
# Jendela video otomatis mati di Linux tanpa layar (Raspberry Pi headless lewat SSH tidak punya DISPLAY),
# karena cv2.imshow akan error di sana. Di laptop Windows tetap tampil.
TAMPILKAN_JENDELA = not (platform.system() == "Linux" and not os.environ.get("DISPLAY")
                         and not os.environ.get("WAYLAND_DISPLAY"))

# Area deteksi (ROI): hanya aspal di depan bumper yang diperiksa.
# Deteksi yang titik tengah kotaknya di luar area ini (dinding, trotoar, langit) dibuang.
# Format (x_kiri, y_atas, x_kanan, y_bawah) dalam pecahan lebar/tinggi frame (0-1).
PAKAI_ROI = True
ROI = (0.15, 0.55, 0.85, 1.0)

# Filter marka jalan: deteksi yang mask-nya didominasi piksel putih terang DAN lebih terang
# dari aspal di sekitarnya (garis jalan, zebra cross) dianggap bukan kerusakan.
# Syarat kontras mencegah retak di aspal terang/frame silau ikut terbuang.
PAKAI_FILTER_MARKA = True
MARKA_MIN_KECERAHAN = 180   # nilai V pada HSV (0-255)
MARKA_MAKS_SATURASI = 40    # nilai S pada HSV (0-255), putih = saturasi rendah
MARKA_BATAS_PROPORSI = 0.4  # >= 40% piksel mask putih -> kandidat marka
MARKA_MIN_KONTRAS = 25      # mask harus lebih terang dari sekitarnya minimal segini (nilai V)

# Filter bahu jalan: deteksi yang mask-nya berisi banyak piksel HIJAU (rumput/tanaman) dibuang.
# Masalah lama: Run 13 sering menandai rumput/tanah di tepi jalan sebagai Crack.
# Dicek 25-11-2026 (dataset_kerja/fitur_bahu.py, hasil_uji/saring_bahu/): ambang 0.10 membuang 64% deteksi
# di video dashcam dan 0 dari 217 deteksi BENAR di test d2+d3. Ambang saturasi ditolak (memotong Patch asli).
PAKAI_FILTER_BAHU = True
BAHU_MAKS_HIJAU = 0.10      # proporsi piksel hijau (H 30-90, S >= 50 pada HSV OpenCV) maksimal di dalam mask

# Sumber video (dibuka oleh src/kamera.py):
#   "picamera"  -> Raspberry Pi Camera Module 3 Wide (picamera2)  <- dipakai di alat
#   0           -> kamera USB / dashcam mode UVC
#   path file   -> video (demo & uji di laptop)
# Bisa juga diganti tanpa mengubah file ini: variabel lingkungan SUMBER_VIDEO=picamera
# Demo: potongan 2 menit (detik 40-160) video dashcam YouTube uji_jatim.mp4 (asli di _arsip/videos_lama_20261029), tidak dipakai saat training
SUMBER_VIDEO = os.environ.get("SUMBER_VIDEO") or os.path.join(BASE_DIR, "videos", "demo_jatim.mp4")
KAMERA_RESOLUSI = (1280, 720)      # ukuran frame yang diambil (YOLO tetap memperkecil ke UKURAN_INPUT_MODEL)
KAMERA_MODE_SENSOR = (2304, 1296)  # CM3: mode binning penuh -> sudut 120 derajat utuh + bisa HDR
KAMERA_FPS = 15                    # cukup; inferensi di Pi hanya ±2-5 FPS
KAMERA_PUTAR_180 = False           # True kalau gambar terbalik (kamera dipasang terbalik di bracket)
KAMERA_HDR = True                  # HDR sensor IMX708 (kurangi silau matahari); otomatis dilewati jika gagal

# ==================== GPS ====================
GPS_MODE = os.environ.get("GPS_MODE", "simulasi")  # "simulasi" atau "serial" (modul Neo-6M)
GPS_PORT = os.environ.get("GPS_PORT", "/dev/serial0")  # port UART Raspberry Pi (GPIO14/15); di Windows mis. "COM3"
GPS_BAUD = 9600
GPS_MAKS_UMUR_DETIK = 3.0 # posisi lebih lama dari ini dianggap tidak valid
GPS_MIN_SATELIT = 4       # fix dengan satelit lebih sedikit dianggap tidak valid
# Raspberry Pi tidak punya baterai jam (RTC), jadi saat offline jamnya bisa salah.
# Pada mode serial, waktu deteksi diambil dari GPS (UTC) lalu diubah ke zona waktu lokal.
ZONA_WAKTU_JAM = 7        # WIB = UTC+7

# Simulasi: kendaraan bergerak lurus dengan kecepatan tetap
GPS_AWAL = (-6.200000, 106.816666)
GPS_SIM_KECEPATAN_KMJ = 30
GPS_SIM_ARAH_DERAJAT = 30   # 0 = utara, 90 = timur

# ==================== PENGIRIMAN ====================
TIMEOUT_KIRIM_DETIK = 5
JEDA_COBA_ULANG_DETIK = 10  # antrean offline dicoba kirim ulang tiap N detik

# ==================== PENCATATAN ====================
RADIUS_DUPLIKAT_M = 10.0  # temuan sejenis dalam radius ini dianggap kerusakan yang sama
                          # (disesuaikan dengan akurasi GPS Neo-6M, sekitar 2,5-10 m)

# Tingkat keparahan ditentukan dari luas mask segmentasi dibanding luas frame (%).
# Confidence TIDAK dipakai, karena itu tingkat keyakinan model, bukan tingkat kerusakan.
BATAS_LUAS_TINGGI = 5.0   # luas >= 5% frame   -> Tinggi
BATAS_LUAS_SEDANG = 1.5   # luas >= 1.5% frame -> Sedang, di bawahnya -> Rendah
KELAS_SELALU_RENDAH = ["patch"]   # tambalan = jalan sudah diperbaiki
# Luas yang dikirim = rata-rata luas jenis yang sama dalam N frame terakhir, supaya keparahan
# tidak bergantung pada satu frame saja (mask bisa terpotong/blur). 1 = tanpa rata-rata.
JENDELA_RATA_LUAS_FRAME = 10

# ==================== INFORMASI MODEL (tampil di dashboard) ====================
# Model: Run I (Kaggle training-v5 versi 11, 02-11-2026): YOLO26n-seg 150 epoch @640, data v5 +
# dataset pothole baru (dataset8/9), dataset4 dibuang, label Crack kotak dataset3 TIDAK ditutup.
# Angka = mAP50 uji ADIL @640 (270 foto, tanpa dataset4/5 yang bocor ke v3);
# di uji yang sama: v3 65.6/65.0, Run C 71.3/71.4, Run E 72.4/72.0, Run H 70.5/70.4, Run J 72.6/71.1.
# YOLO26 butuh ultralytics >= 8.4 (juga di Raspberry Pi).
# Model lama: v3 _arsip/model_v3_20261031/, Run C _arsip/model_runC_20261031/, Run E _arsip/model_runE_20261102/,
# Run H _arsip/model_runH_20261105/ (lebih sedikit deteksi bahu jalan di video desa).
# Kalau best.pt diganti, perbarui juga angka di sini.
INFO_MODEL = {
    "model": "YOLO26n-seg Run I (best.pt)",
    "dataset": "3 kelas: Pothole, Crack, Patch",
    "epoch": 150,
    "map50_box": "75.1%",    # mAP50 box (deteksi) di uji ADIL
    "map50_mask": "74.0%",   # mAP50 mask (segmentasi) di uji ADIL
    "status": "Selesai",
}
