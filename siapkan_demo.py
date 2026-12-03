"""Siapkan dashboard kosong untuk demo.

Data deteksi lama (JSON, Excel, foto, log, antrean) DIPINDAH ke _arsip/backup_demo_<waktu>/,
tidak dihapus, jadi bisa dikembalikan kapan saja.

python siapkan_demo.py
"""
import os
import shutil
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import config  # noqa: E402

tujuan = os.path.join(config.BASE_DIR, "_arsip", "backup_demo_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
dipindah = []
for path in [config.FILE_JSON, config.FILE_EXCEL, config.FILE_ANTREAN, config.FILE_LOG_DETEKSI,
             config.FILE_LOG_KINERJA, config.FOLDER_GAMBAR]:
    if os.path.exists(path):
        os.makedirs(tujuan, exist_ok=True)
        shutil.move(path, os.path.join(tujuan, os.path.basename(path)))
        dipindah.append(os.path.basename(path))

if dipindah:
    print("Data lama dipindah ke", tujuan, ":", ", ".join(dipindah))
else:
    print("Tidak ada data lama, dashboard sudah kosong.")
print("Siap demo: jalankan server.py, lalu detect.py.")
