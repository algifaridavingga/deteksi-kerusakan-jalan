"""Buat lembar contoh foto dataset bersih beserta labelnya, untuk dicek mata.

python dataset_kerja/lihat_sampel.py [awalan_nama] [jumlah]   contoh: python dataset_kerja/lihat_sampel.py dataset3 12
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

WARNA = [(0, 0, 255), (255, 255, 0), (0, 255, 0)]   # Pothole merah, Crack cyan, Patch hijau
DASAR = Path(__file__).parent
awalan = sys.argv[1] if len(sys.argv) > 1 else ""
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
semua = sorted((DASAR / "bersih" / "train" / "images").glob(f"{awalan}*"))
random.Random(0).shuffle(semua)
tile = []
for im in semua[:n]:
    img = cv2.imread(str(im))
    h, w = img.shape[:2]
    lbl = im.parent.parent / "labels" / (im.stem + ".txt")
    lapis = img.copy()
    for l in lbl.read_text().splitlines():
        p = l.split()
        pts = (np.array(p[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(lapis, [pts], WARNA[int(p[0])])
        cv2.polylines(img, [pts], True, WARNA[int(p[0])], 2)
    img = cv2.resize(cv2.addWeighted(lapis, 0.35, img, 0.65, 0), (320, 320))
    cv2.putText(img, im.stem[:28], (4, 16), 0, 0.45, (0, 255, 255), 1)
    tile.append(img)
while len(tile) % 4:
    tile.append(np.zeros_like(tile[0]))
out = DASAR / "laporan" / f"sampel_{awalan or 'semua'}.jpg"
cv2.imwrite(str(out), np.vstack([np.hstack(tile[r:r + 4]) for r in range(0, len(tile), 4)]))
print(out)
