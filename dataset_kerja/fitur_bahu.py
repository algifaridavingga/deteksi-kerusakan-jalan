"""
Eksperimen saringan "bahu jalan" (tanpa training ulang): apakah warna mask bisa membedakan
deteksi palsu di tanah/rumput bahu jalan dari kerusakan asli di aspal?

Fitur per deteksi (conf >= 0.5, Run 13): rata-rata saturasi mask, proporsi piksel hijau,
proporsi piksel "tanah" (coklat/jingga jenuh), luas mask (% frame).
Sumber:
  - TEST lokal d2+d3 (bagian ADIL): deteksi dicocokkan ke label (IoU kotak >= 0.3) -> TP / FP
  - video demo + uji (dashcam Indonesia): diasumsikan sebagian besar FP bahu jalan (cek visual)
Keluaran: hasil_uji/saring_bahu/fitur.csv + ringkasan di layar.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(AKAR / "src"))
import analisis_crack as ac  # noqa: E402
import config  # noqa: E402
import detect  # noqa: E402

model = YOLO(str(AKAR / "models" / "best.pt"), task="segment")
NAMA = ["Pothole", "Crack", "Patch"]


def fitur(img, mask_bool):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    px = hsv[mask_bool]
    if len(px) == 0:
        return None
    h, s, v = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
    hijau = ((h >= 30) & (h <= 90) & (s >= 50)).mean()
    tanah = ((h >= 5) & (h < 30) & (s >= 70)).mean()
    return {"sat": s.mean(), "hijau": hijau, "tanah": tanah, "bukan_abu": ((s >= 60)).mean(),
            "luas": mask_bool.mean() * 100, "v": v.mean()}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def deteksi(img):
    r = model(img, imgsz=640, conf=0.5, verbose=False, retina_masks=True)[0]
    out = []
    if r.masks is None:
        return out
    for i, b in enumerate(r.boxes):
        m = r.masks.data[i].cpu().numpy() > 0.5
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
        out.append((int(b.cls[0]), float(b.conf[0]), b.xyxy[0].tolist(), m))
    return out


baris = []
# --- test d2+d3 ---
for f in ac.baca():
    if f["split"] != "test" or f["ds"] not in ("dataset2", "dataset3"):
        continue
    img = cv2.imread(str(f["path"]))
    ac.bersihkan_marka(f, img)
    hgt, wgt = img.shape[:2]
    gt = []
    for c, p in f["poly"]:
        xs, ys = np.array(p[0::2]) * wgt, np.array(p[1::2]) * hgt
        gt.append((c, [xs.min(), ys.min(), xs.max(), ys.max()]))
    for c, conf, box, m in deteksi(img):
        ft = fitur(img, m)
        if ft is None:
            continue
        tp = any(gc == c and iou(box, gb) >= 0.3 for gc, gb in gt)
        baris.append({"sumber": "test", "file": f["path"].name, "kelas": NAMA[c], "conf": conf,
                      "status": "TP" if tp else "FP", **ft})
print("test selesai:", len(baris))
# --- video ---
for vid in [AKAR / "videos" / "demo_jatim.mp4", AKAR / "_arsip" / "videos_lama_20261029" / "uji_video2.mp4"]:
    if not vid.exists():
        continue
    cap = cv2.VideoCapture(str(vid))
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        n += 1
        if n % 10:
            continue
        for c, conf, box, m in deteksi(img):
            cx = (box[0] + box[2]) / 2 / img.shape[1]
            cy = (box[1] + box[3]) / 2 / img.shape[0]
            x1, y1, x2, y2 = config.ROI
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            ft = fitur(img, m)
            if ft:
                baris.append({"sumber": vid.stem, "file": f"f{n}", "kelas": NAMA[c], "conf": conf,
                              "status": "video", **ft})
    print(vid.stem, "selesai")

out = AKAR / "hasil_uji" / "saring_bahu" / "fitur.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(baris[0]))
    w.writeheader()
    w.writerows(baris)
import statistics as st
for grp in ["TP", "FP", "video"]:
    g = [b for b in baris if b["status"] == grp]
    if g:
        print(grp, len(g), {k: round(st.median(b[k] for b in g), 3) for k in ("sat", "hijau", "tanah", "bukan_abu", "luas")})
