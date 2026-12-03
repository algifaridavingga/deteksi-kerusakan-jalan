"""
Metrik alternatif untuk models/best.pt (Run I) di test set lokal v5 (dataset2, dataset3, dataset5).

Yang dihitung (semua di foto test yang SAMA, label tidak diubah):
  1. mAP50 mask 3 kelas (acuan, sama dengan Ultralytics val)
  2. mAP50 mask 1 kelas "Kerusakan" (single_cls=True)
  3. mAP50 mask dengan TTA (augment=True), kalau didukung
  4. Metrik piksel per kelas: IoU dan F1 (Dice) gabungan semua foto, pada conf 0.25
     -> mengukur "apakah area kerusakan tertangkap", tidak menghukum pecahan polygon

Jalankan dari folder CODINGAN:  python dataset_kerja/metrik_alternatif.py
Hasil: hasil_uji/metrik_alternatif/LAPORAN.md
"""
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import analisis_crack as ac   # noqa: E402

AKAR = Path(__file__).parent.parent
MODEL = AKAR / "models" / "best.pt"
KELUAR = AKAR / "hasil_uji" / "metrik_alternatif"
UJI = KELUAR / "_uji"
NAMA = ["Pothole", "Crack", "Patch"]
CONF = 0.25
GRUP = {"d2+d3 (bagian ADIL)": ("dataset2", "dataset3"), "dataset5": ("dataset5",),
        "d2+d3+d5": ("dataset2", "dataset3", "dataset5")}


def siapkan():
    foto = ac.baca()
    uji = []
    for f in foto:
        if f["split"] != "test" or f["ds"] not in ("dataset2", "dataset3", "dataset5"):
            continue
        img = cv2.imread(str(f["path"]))
        ac.bersihkan_marka(f, img)
        if f["poly"]:
            uji.append((f, img))
    shutil.rmtree(UJI, ignore_errors=True)
    folder = {}
    for g, dss in GRUP.items():
        d = UJI / g.split(" ")[0].replace("+", "_")
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)
        for f, img in uji:
            if f["ds"] in dss:
                nama = f"{f['ds']}_{f['path'].stem}"
                cv2.imwrite(str(d / "images" / f"{nama}.jpg"), img)
                (d / "labels" / f"{nama}.txt").write_text(
                    "\n".join(f"{c} " + " ".join(f"{x:.6f}" for x in p) for c, p in f["poly"]) + "\n")
        (d / "data.yaml").write_text(f"path: {d.as_posix()}\ntrain: images\nval: images\n"
                                     f"nc: 3\nnames: {NAMA}\n")
        folder[g] = d
    return uji, folder


def piksel(model, isi):
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for f, img in isi:
        h, w = img.shape[:2]
        gt = {c: np.zeros((h, w), bool) for c in range(3)}
        for c, p in f["poly"]:
            gt[c] |= ac.mask_poly(p, w, h)
        pr = {c: np.zeros((h, w), bool) for c in range(3)}
        r = model.predict(img, conf=CONF, imgsz=640, verbose=False, retina_masks=True)[0]
        if r.masks is not None:
            for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                pr[c] |= cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        gt["semua"] = gt[0] | gt[1] | gt[2]
        pr["semua"] = pr[0] | pr[1] | pr[2]
        for c in [0, 1, 2, "semua"]:
            tp[c] += (gt[c] & pr[c]).sum()
            fp[c] += (~gt[c] & pr[c]).sum()
            fn[c] += (gt[c] & ~pr[c]).sum()
    hasil = {}
    for c in [0, 1, 2, "semua"]:
        iou = tp[c] / max(tp[c] + fp[c] + fn[c], 1)
        f1 = 2 * tp[c] / max(2 * tp[c] + fp[c] + fn[c], 1)
        hasil[c] = (iou, f1, tp[c] / max(tp[c] + fp[c], 1), tp[c] / max(tp[c] + fn[c], 1))
    return hasil


def main():
    uji, folder = siapkan()
    model = YOLO(str(MODEL))
    baris = [f"# Metrik alternatif - {MODEL.name} (Run I)", "",
             "Test set lokal v5 (label asli, tidak diubah). dataset6/8/9 tidak ada di lokal.",
             f"Metrik piksel pada conf {CONF}. Target TA 85%.", "",
             "## mAP50 mask", "",
             "| grup | gbr | 3 kelas | Pothole | Crack | Patch | 1 kelas | 3 kelas + TTA |",
             "|---|---|---|---|---|---|---|---|"]
    for g, d in folder.items():
        n = len(list((d / "images").iterdir()))
        a = model.val(data=str(d / "data.yaml"), split="val", imgsz=640, verbose=False, plots=False)
        per = dict(zip(a.ap_class_index, a.seg.ap50))
        b = model.val(data=str(d / "data.yaml"), split="val", imgsz=640, verbose=False, plots=False,
                      single_cls=True)
        try:
            t = model.val(data=str(d / "data.yaml"), split="val", imgsz=640, verbose=False,
                          plots=False, augment=True).seg.map50
            t = f"{t:.1%}"
        except Exception as e:   # beberapa arsitektur tidak mendukung TTA
            t = f"tidak didukung ({type(e).__name__})"
        baris.append(f"| {g} | {n} | {a.seg.map50:.1%} | "
                     + " | ".join(f"{per.get(i, float('nan')):.1%}" for i in range(3))
                     + f" | {b.seg.map50:.1%} | {t} |")
        print(baris[-1])
    baris += ["", "## Metrik piksel (gabungan semua foto)", "",
              "| grup | kelas | IoU | F1 (Dice) | presisi | recall |", "|---|---|---|---|---|---|"]
    for g, dss in GRUP.items():
        h = piksel(model, [(f, img) for f, img in uji if f["ds"] in dss])
        for c, (iou, f1, p, r) in h.items():
            nama = NAMA[c] if c != "semua" else "SEMUA (1 kelas)"
            baris.append(f"| {g} | {nama} | {iou:.1%} | {f1:.1%} | {p:.1%} | {r:.1%} |")
        print("\n".join(baris[-4:]))
    KELUAR.mkdir(parents=True, exist_ok=True)
    (KELUAR / "LAPORAN.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    shutil.rmtree(UJI, ignore_errors=True)
    print("\n".join(baris))


if __name__ == "__main__":
    main()
