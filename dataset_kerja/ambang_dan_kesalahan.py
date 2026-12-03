"""
(1) Ambang conf per kelas untuk SISTEM: dipilih di VALID (F1 per objek, IoU>=0.5, mask), dilaporkan di TEST.
(2) Analisis kesalahan Run 13: confusion matrix TEST (Ultralytics, conf 0.25) + contoh gambar salah.
Data: dataset2+dataset3 lokal (bagian ADIL), label asli.

Jalankan dari folder CODINGAN:  python dataset_kerja/ambang_dan_kesalahan.py
Hasil: hasil_uji/ambang_dan_kesalahan/LAPORAN.md (+ gambar plot Ultralytics)
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import metrik_lengkap as ml   # noqa: E402

AKAR = Path(__file__).parent.parent
KELUAR = AKAR / "hasil_uji" / "ambang_dan_kesalahan"
NAMA = ["Pothole", "Crack", "Patch"]


def main():
    n = ml.siapkan()
    shutil.rmtree(KELUAR, ignore_errors=True)
    model = YOLO(str(AKAR / "models" / "best.pt"))
    r = {}
    for s in ("valid", "test"):
        r[s] = model.val(data=str(ml.UJI / s / "data.yaml"), split="val", imgsz=640, verbose=False,
                         plots=True, project=str(KELUAR), name=s, exist_ok=True)
    px = r["valid"].seg.px
    idx_v = list(r["valid"].ap_class_index)
    idx_t = list(r["test"].ap_class_index)
    baris = ["# Ambang conf per kelas + analisis kesalahan Run 13", "",
             f"dataset2+3 lokal: VALID {n['valid']} foto, TEST {n['test']} foto. F1 per objek (mask, IoU>=0.5).", "",
             "## 1. Ambang conf per kelas (dipilih di VALID)", "",
             "| kelas | conf terbaik (valid) | F1 valid | F1 test @conf itu | F1 test @0.50 (sistem sekarang) |",
             "|---|---|---|---|---|"]
    for c in range(3):
        if c not in idx_v or c not in idx_t:
            continue
        fv = r["valid"].seg.f1_curve[idx_v.index(c)]
        ft = r["test"].seg.f1_curve[idx_t.index(c)]
        i = int(np.argmax(fv))
        j = int(np.argmin(np.abs(px - 0.5)))
        baris.append(f"| {NAMA[c]} | {px[i]:.2f} | {fv[i]:.1%} | {ft[i]:.1%} | {ft[j]:.1%} |")
    cm = r["test"].confusion_matrix.matrix   # baris = prediksi, kolom = label asli (urutan + background)
    lab = NAMA + ["latar (tidak ada)"]
    baris += ["", "## 2. Confusion matrix TEST (jumlah objek, conf 0.25, IoU 0.5)", "",
              "Baris = tebakan model, kolom = label asli. Diagonal = benar.", "",
              "| tebakan \\ asli | " + " | ".join(lab) + " |", "|---" * (len(lab) + 1) + "|"]
    for i, nm in enumerate(lab):
        baris.append(f"| {nm} | " + " | ".join(str(int(v)) for v in cm[i]) + " |")
    tot = cm.sum(0)
    baris += ["", "Ringkasan per kelas (dari label asli):"]
    for c in range(3):
        if tot[c]:
            baris.append(f"- {NAMA[c]}: benar {int(cm[c, c])}/{int(tot[c])} ({cm[c, c] / tot[c]:.0%}), "
                         f"terlewat {int(cm[3, c])} ({cm[3, c] / tot[c]:.0%}), "
                         f"tertukar kelas lain {int(tot[c] - cm[c, c] - cm[3, c])}")
    for c in range(3):
        baris.append(f"- Tebakan {NAMA[c]} palsu (tidak ada di label): {int(cm[c, 3])}")
    baris += ["", "Plot Ultralytics (kurva F1/PR, confusion matrix, contoh tebakan vs label): folder valid/ dan test/."]
    (KELUAR / "LAPORAN.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    shutil.rmtree(ml.UJI, ignore_errors=True)
    print("\n".join(baris))


if __name__ == "__main__":
    main()
