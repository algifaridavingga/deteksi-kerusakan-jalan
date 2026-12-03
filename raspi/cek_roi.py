"""
Cek area deteksi (ROI) pada gambar kamera asli, supaya stang/spion/bodi motor dan langit tidak ikut diperiksa.

    python raspi/cek_roi.py tes.jpg                       # ROI dari config.py
    python raspi/cek_roi.py tes.jpg --roi 0.1 0.5 0.9 0.95  # coba ROI lain (x1 y1 x2 y2, pecahan 0-1)
Di Pi ambil gambar dulu:  rpicam-still -o tes.jpg --width 1280 --height 720
Hasil: <nama>_roi.jpg (kotak kuning = ROI, garis bantu tiap 10 %). Kalau cocok, salin angka ke ROI di src/config.py.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("gambar")
p.add_argument("--roi", type=float, nargs=4, default=config.ROI)
a = p.parse_args()
img = cv2.imread(a.gambar)
if img is None:
    sys.exit(f"Gambar tidak bisa dibaca: {a.gambar}")
h, w = img.shape[:2]
for i in range(1, 10):
    cv2.line(img, (int(w * i / 10), 0), (int(w * i / 10), h), (200, 200, 200), 1)
    cv2.line(img, (0, int(h * i / 10)), (w, int(h * i / 10)), (200, 200, 200), 1)
    cv2.putText(img, f"{i/10:.1f}", (int(w * i / 10) + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, f"{i/10:.1f}", (2, int(h * i / 10) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
x1, y1, x2, y2 = a.roi
cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w) - 1, int(y2 * h) - 1), (0, 255, 255), 3)
cv2.putText(img, f"ROI {x1} {y1} {x2} {y2}", (int(x1 * w) + 5, int(y1 * h) + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
out = str(Path(a.gambar).with_name(Path(a.gambar).stem + "_roi.jpg"))
cv2.imwrite(out, img)
print(f"Tersimpan: {out}  (ROI {x1} {y1} {x2} {y2})")
