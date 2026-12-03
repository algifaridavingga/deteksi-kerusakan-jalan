#!/bin/bash
# Pasang semua kebutuhan proyek di Raspberry Pi 4B (Raspberry Pi OS 64-bit Bookworm).
# Jalankan dari folder proyek di Pi:  bash raspi/setup_raspi.sh
set -e
cd "$(dirname "$0")/.."

if [ "$(uname -m)" != "aarch64" ]; then
    echo "OS bukan 64-bit (uname -m = $(uname -m)). Flash ulang pakai Raspberry Pi OS (64-bit)."
    exit 1
fi

echo "== 1. Paket sistem (termasuk picamera2 untuk Camera Module 3 & v4l-utils untuk HDR) =="
sudo apt update
sudo apt install -y python3-venv python3-pip libgl1 libglib2.0-0 \
    python3-picamera2 python3-libcamera rpicam-apps v4l-utils

echo "== 2. Virtual env (.venv) =="
# --system-site-packages: picamera2/libcamera hanya tersedia lewat apt, jadi venv harus bisa melihatnya
if [ -d .venv ] && ! grep -q "include-system-site-packages = true" .venv/pyvenv.cfg; then
    echo "venv lama tanpa system-site-packages -> dibuat ulang"
    rm -rf .venv
fi
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -U pip
# PyTorch versi CPU untuk ARM (lebih kecil dari versi default)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# opencv dari pip (picamera2 dari apt tetap terlihat karena system-site-packages)
pip install -r requirements.txt
pip install ncnn

echo "== 3. Export model ke NCNN (format tercepat untuk CPU ARM) =="
python - <<'EOF'
from ultralytics import YOLO
YOLO("models/best.pt").export(format="ncnn", imgsz=640)
EOF

echo "== 4. Cek kamera & GPS =="
rpicam-hello --list-cameras || echo "Kamera belum terdeteksi: cek kabel FFC lalu reboot"
python -c "import picamera2; print('picamera2 OK')" || echo "picamera2 tidak terbaca dari venv"
ls -l /dev/serial0 2>/dev/null || echo "UART belum aktif: sudo raspi-config -> Interface -> Serial Port (login shell NO, hardware YES)"
groups | grep -q dialout || { sudo usermod -aG dialout "$USER"; echo "User ditambahkan ke grup dialout (logout/login dulu)"; }

echo
echo "Selesai. Langkah berikutnya (lihat raspi/PANDUAN.md):"
echo "  source .venv/bin/activate && python raspi/ukur_fps.py"
echo "  python raspi/cek_gps.py"
