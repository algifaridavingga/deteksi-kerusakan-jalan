"""Contoh deteksi Run 13 (models/best.pt) di TEST dataset2+3: kiri = label asli, kanan = tebakan model (conf 0.5)."""
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import analisis_crack as ac  # noqa: E402

AKAR = Path(__file__).parent.parent
KELUAR = AKAR / "hasil_uji" / "contoh_deteksi"
WARNA = {0: (60, 60, 230), 1: (40, 200, 240), 2: (230, 160, 60)}  # BGR: Pothole merah, Crack kuning, Patch biru
NAMA = ["Pothole", "Crack", "Patch"]


def gambar(img, polys, judul):
    o = img.copy()
    lap = img.copy()
    for c, p in polys:
        cv2.fillPoly(lap, [p], WARNA[c])
        cv2.polylines(o, [p], True, WARNA[c], 2)
    o = cv2.addWeighted(lap, 0.35, o, 0.65, 0)
    for c, p in polys:
        cv2.polylines(o, [p], True, WARNA[c], 2)
        x, y = p.min(0)
        cv2.putText(o, NAMA[c], (int(x), max(int(y) - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WARNA[c], 2)
    cv2.rectangle(o, (0, 0), (o.shape[1], 30), (30, 30, 30), -1)
    cv2.putText(o, judul, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return o


def main():
    model = YOLO(str(AKAR / "models" / "best.pt"))
    data = []
    for f in ac.baca():
        if f["split"] != "test" or f["ds"] not in ("dataset2", "dataset3"):
            continue
        img = cv2.imread(str(f["path"]))
        ac.bersihkan_marka(f, img)
        if not f["poly"]:
            continue
        h, w = img.shape[:2]
        lab = [(c, (np.array(p).reshape(-1, 2) * [w, h]).astype(np.int32)) for c, p in f["poly"]]
        r = model.predict(img, conf=0.5, imgsz=640, verbose=False)[0]
        pre = []
        if r.masks is not None:
            for c, p in zip(r.boxes.cls.tolist(), r.masks.xy):
                if len(p) >= 3:
                    pre.append((int(c), p.astype(np.int32)))
        nl = [sum(c == k for c, _ in lab) for k in range(3)]
        npr = [sum(c == k for c, _ in pre) for k in range(3)]
        data.append((f, img, lab, pre, nl, npr))
    pilih = {}
    for k, nama in enumerate(NAMA):   # deteksi benar: jumlah per kelas sama, kelas k ada
        for d in data:
            if d[4] == d[5] and d[4][k] >= 1 and sum(d[4]) <= 4 and id(d) not in [id(x) for x in pilih.values()]:
                pilih[f"benar_{nama}"] = d
                break
    salah = sorted([d for d in data if d[4][1] >= 2 and d[5][1] == 0], key=lambda d: -d[4][1])
    if salah:
        pilih["salah_Crack"] = salah[0]
    for kunci, (f, img, lab, pre, nl, npr) in pilih.items():
        a = gambar(img, lab, "Label asli")
        b = gambar(img, pre, "Tebakan Run 13")
        sela = np.full((img.shape[0], 8, 3), 255, np.uint8)
        cv2.imwrite(str(KELUAR / f"{kunci}.jpg"), np.hstack([a, sela, b]))
        print(kunci, f["ds"], f["path"].name, "label", nl, "tebakan", npr)


if __name__ == "__main__":
    main()
