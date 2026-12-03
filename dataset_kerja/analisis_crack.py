"""
Analisis error kelas Crack untuk model terpasang (models/best.pt = Run E).

Test set = foto split_baru "test" di laporan/daftar_foto.csv (split v5, dataset2-5 dari mentah/).
Aturan label mengikuti v5: label kotak TIDAK dibuang (hanya ditandai), Crack putih/terang (marka) dibuang.
dataset6/8/9 tidak ada di lokal (diunduh via Roboflow di Kaggle), jadi tidak ikut.

Jalankan dari folder CODINGAN:  python dataset_kerja/analisis_crack.py
Hasil: hasil_uji/analisis_crack/ (LAPORAN.md, confusion matrix, contoh gambar)
"""
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import olah_dataset as od   # noqa: E402

AKAR = Path(__file__).parent.parent
MODEL = AKAR / "models" / "best.pt"
KELUAR = AKAR / "hasil_uji" / "analisis_crack"
UJI = KELUAR / "_uji"
CONF = 0.25          # ambang tampil (dashboard pakai 0.5, val Ultralytics 0.001)
IOU_TEPAT = 0.5      # sama dengan mAP50
IOU_SEBAGIAN = 0.1
WARNA = {0: (0, 0, 255), 1: (0, 200, 255), 2: (255, 120, 0)}


def mask_poly(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    pts = (np.array(poly, np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def gaya(poly, w, h):
    """Ciri bentuk label: luas % frame, isi (luas / luas kotak pembatas), jumlah titik, kotak?"""
    pts = (np.array(poly, np.float32).reshape(-1, 2) * [w, h]).astype(np.float32)
    luas = cv2.contourArea(pts)
    x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
    return {"luas": luas / (w * h) * 100, "isi": luas / max(bw * bh, 1),
            "titik": len(pts), "kotak": od.kotak(poly)}


def baca():
    split = {}
    for r in csv.DictReader(open(od.LAPORAN / "daftar_foto.csv", encoding="utf-8")):
        split[(r["dataset"], r["file"])] = r["split_baru"]
    foto = od.baca_semua()
    for f in foto:
        f["split"] = split.get((f["ds"], f["path"].name), "-")
    return foto


def bersihkan_marka(f, img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    simpan = []
    for c, p in f["poly"]:
        if c == 1 and not od.kotak(p):
            prop, kontras = od.cek_marka(img, hsv, p)
            if prop >= od.MARKA_PROP and kontras >= od.MARKA_KONTRAS:
                continue
        simpan.append((c, p))
    f["poly"] = simpan


def main():
    foto = baca()
    shutil.rmtree(UJI, ignore_errors=True)
    KELUAR.mkdir(parents=True, exist_ok=True)

    # ---- 1. gaya label Crack per dataset (train + test) ----
    gaya_ds = defaultdict(list)
    uji = []
    for f in foto:
        if f["split"] not in ("train", "test"):
            continue
        img = cv2.imread(str(f["path"]))
        bersihkan_marka(f, img)
        h, w = img.shape[:2]
        for c, p in f["poly"]:
            if c == 1:
                gaya_ds[f["ds"]].append(gaya(p, w, h))
        if f["split"] == "test" and f["poly"]:
            uji.append((f, img))

    # ---- 2. val Ultralytics per dataset (mAP50 mask + confusion matrix) ----
    model = YOLO(str(MODEL))
    per_ds = defaultdict(list)
    for f, img in uji:
        per_ds[f["ds"]].append((f, img))
    per_ds["SEMUA"] = uji
    hasil_val = []
    for ds, isi in per_ds.items():
        d = UJI / ds
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)
        for f, img in isi:
            nama = f"{f['ds']}_{f['path'].stem}"
            cv2.imwrite(str(d / "images" / f"{nama}.jpg"), img)
            (d / "labels" / f"{nama}.txt").write_text(
                "\n".join(f"{c} " + " ".join(f"{x:.6f}" for x in p) for c, p in f["poly"]) + "\n")
        (d / "data.yaml").write_text(f"path: {d.as_posix()}\ntrain: images\nval: images\n"
                                     "nc: 3\nnames: ['Pothole', 'Crack', 'Patch']\n")
        m = model.val(data=str(d / "data.yaml"), split="val", imgsz=640, verbose=False,
                      plots=ds == "SEMUA", project=str(KELUAR), name="val_semua", exist_ok=True)
        per = dict(zip(m.ap_class_index, m.seg.ap50))
        n_crack = sum(c == 1 for f, _ in isi for c, _ in f["poly"])
        hasil_val.append((ds, len(isi), n_crack, m.seg.map50, *(per.get(i, float("nan")) for i in range(3))))

    # ---- 3. pencocokan per label Crack (conf CONF, mask IoU) ----
    kategori = Counter()
    kat_ds = defaultdict(Counter)
    kat_gaya = defaultdict(list)            # kategori -> ciri label
    fp = Counter()
    piksel = defaultdict(lambda: [0, 0, 0])  # ds -> [irisan, gt, pred] piksel Crack
    contoh = defaultdict(list)
    for f, img in uji:
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=640, conf=CONF, retina_masks=True, verbose=False)[0]
        pred = []
        if r.masks is not None:
            for mk, c, s in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(),
                                r.boxes.conf.cpu().numpy()):
                pred.append((int(c), mk[:h, :w], float(s)))
        gt = [(c, mask_poly(p, w, h), p) for c, p in f["poly"]]
        crack_gt = np.zeros((h, w), bool)
        crack_pr = np.zeros((h, w), bool)
        for c, m, _ in gt:
            if c == 1:
                crack_gt |= m
        for c, m, _ in pred:
            if c == 1:
                crack_pr |= m
        pk = piksel[f["ds"]]
        pk[0] += (crack_gt & crack_pr).sum(); pk[1] += crack_gt.sum(); pk[2] += crack_pr.sum()

        salah_img = 0
        for c, m, p in gt:
            if c != 1:
                continue
            i_crack = max([iou(m, pm) for pc, pm, _ in pred if pc == 1], default=0)
            i_lain = max([iou(m, pm) for pc, pm, _ in pred if pc != 1], default=0)
            tutup = crack_pr[m].mean() if m.any() else 0   # bagian label yang tertutup prediksi Crack
            if i_crack >= IOU_TEPAT:
                k = "tepat (IoU>=0.5)"
            elif i_crack >= IOU_SEBAGIAN or tutup >= 0.3:
                k = "kena sebagian (bentuk/pecahan beda)"
            elif i_lain >= IOU_SEBAGIAN:
                k = "salah kelas"
            else:
                k = "terlewat"
                salah_img += 1
            kategori[k] += 1
            kat_ds[f["ds"]][k] += 1
            kat_gaya[k].append(gaya(p, w, h))
        for pc, pm, _ in pred:
            if pc != 1:
                continue
            if max([iou(pm, m) for c, m, _ in gt if c == 1], default=0) >= IOU_SEBAGIAN \
                    or (crack_gt[pm].mean() if pm.any() else 0) >= 0.3:
                continue
            lain = max([iou(pm, m) for c, m, _ in gt if c != 1], default=0)
            fp["di atas label kelas lain" if lain >= IOU_SEBAGIAN else "di area tanpa label"] += 1
            salah_img += 1
        if salah_img:
            contoh[f["ds"]].append((salah_img, f, img, gt, pred))

    # ---- 4. gambar contoh: kiri label, kanan prediksi ----
    for ds, isi in contoh.items():
        isi.sort(key=lambda x: -x[0])
        panel = []
        for _, f, img, gt, pred in isi[:6]:
            kiri, kanan = img.copy(), img.copy()
            for c, m, _ in gt:
                kiri[m] = (0.5 * kiri[m] + 0.5 * np.array(WARNA[c])).astype(np.uint8)
            for c, m, s in pred:
                kanan[m] = (0.5 * kanan[m] + 0.5 * np.array(WARNA[c])).astype(np.uint8)
            baris = np.hstack([cv2.resize(kiri, (480, 360)), cv2.resize(kanan, (480, 360))])
            cv2.putText(baris, f"{f['path'].stem[:40]} | kiri: label, kanan: prediksi E", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            panel.append(baris)
        cv2.imwrite(str(KELUAR / f"contoh_{ds}.jpg"), np.vstack(panel))

    # ---- 5. laporan ----
    rata = lambda xs, k: np.mean([x[k] for x in xs]) if xs else float("nan")
    L = ["# Analisis error Crack - models/best.pt (Run E)", "",
         f"Test set split v5 lokal (dataset2-5; dataset6/8/9 tidak ada di lokal). conf {CONF}, imgsz 640.",
         "Warna contoh: merah Pothole, kuning Crack, biru Patch.", "",
         "## 1. mAP50 mask per dataset", "",
         "| dataset | foto | label Crack | mask all | Pothole | Crack | Patch |", "|---|---|---|---|---|---|---|"]
    for ds, n, nc, a, p, c, t in hasil_val:
        L.append(f"| {ds} | {n} | {nc} | {a:.1%} | {p:.1%} | {c:.1%} | {t:.1%} |")
    L += ["", "## 2. Nasib tiap label Crack", "",
          "| dataset | " + " | ".join(sorted(kategori)) + " |", "|---" * (len(kategori) + 1) + "|"]
    for ds in sorted(kat_ds) + ["SEMUA"]:
        c = kategori if ds == "SEMUA" else kat_ds[ds]
        n = sum(c.values())
        L.append(f"| {ds} | " + " | ".join(f"{c[k]} ({c[k] / n:.0%})" for k in sorted(kategori)) + " |")
    L += ["", "Prediksi Crack yang tidak menyentuh label Crack: " +
          ", ".join(f"{k} {v}" for k, v in fp.items()), "",
          "## 3. Kecocokan piksel Crack (mengabaikan cara label dipecah jadi objek)", "",
          "| dataset | IoU piksel | recall piksel | presisi piksel |", "|---|---|---|---|"]
    for ds, (i, g, p) in sorted(piksel.items()):
        L.append(f"| {ds} | {i / max(g + p - i, 1):.1%} | {i / max(g, 1):.1%} | {i / max(p, 1):.1%} |")
    L += ["", "## 4. Ciri label Crack per kategori (test)", "",
          "| kategori | jumlah | luas rata2 (% frame) | isi rata2 | titik rata2 | label kotak |", "|---|---|---|---|---|---|"]
    for k, xs in sorted(kat_gaya.items()):
        L.append(f"| {k} | {len(xs)} | {rata(xs, 'luas'):.2f} | {rata(xs, 'isi'):.2f} | "
                 f"{rata(xs, 'titik'):.0f} | {sum(x['kotak'] for x in xs) / len(xs):.0%} |")
    L += ["", "## 5. Gaya label Crack per dataset (train + test)", "",
          "isi = luas polygon / luas kotak pembatasnya (1 = kotak penuh, kecil = garis tipis).", "",
          "| dataset | label | luas median (% frame) | isi median | titik median | label kotak |", "|---|---|---|---|---|---|"]
    for ds, xs in sorted(gaya_ds.items()):
        L.append(f"| {ds} | {len(xs)} | {np.median([x['luas'] for x in xs]):.2f} | "
                 f"{np.median([x['isi'] for x in xs]):.2f} | {np.median([x['titik'] for x in xs]):.0f} | "
                 f"{sum(x['kotak'] for x in xs) / len(xs):.0%} |")
    (KELUAR / "LAPORAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    shutil.rmtree(UJI, ignore_errors=True)
    print("\n".join(L))


if __name__ == "__main__":
    main()
