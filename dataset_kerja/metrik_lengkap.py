"""
Metrik lengkap semua model di VALID dan TEST lokal (dataset2+dataset3, bagian dari ADIL), label asli:
mAP50, mAP50-95, precision, recall (box & mask) + per kelas.
Tujuan: (1) cek apakah Run 13 (I) juga terbaik menurut VALID (pemilihan model yang benar),
        (2) melengkapi metrik Run 13 untuk buku (mAP50-95, P, R).

Jalankan dari folder CODINGAN:  python dataset_kerja/metrik_lengkap.py
Hasil: hasil_uji/metrik_lengkap/LAPORAN.md
"""
import shutil
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import analisis_crack as ac   # noqa: E402

AKAR = Path(__file__).parent.parent
UP = AKAR / "kaggle" / "_upload"
MODEL = {"Run 7 (C, YOLO11n)": UP / "best-runc" / "best_runC.pt",
         "Run 9 (E, YOLO11n)": UP / "best-rune" / "best_runE.pt",
         "Run 12 (H, YOLO26n)": UP / "best-runh" / "best_runH.pt",
         "Run 13 (I, YOLO26n)": UP / "best-runi" / "best_runI.pt"}
KELUAR = AKAR / "hasil_uji" / "metrik_lengkap"
UJI = KELUAR / "_uji"
NAMA = ["Pothole", "Crack", "Patch"]


def siapkan():
    shutil.rmtree(UJI, ignore_errors=True)
    n = {}
    for f in ac.baca():
        if f["split"] not in ("valid", "test") or f["ds"] not in ("dataset2", "dataset3"):
            continue
        img = cv2.imread(str(f["path"]))
        ac.bersihkan_marka(f, img)
        if not f["poly"]:
            continue
        d = UJI / f["split"]
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
        nama = f"{f['ds']}_{f['path'].stem}"
        cv2.imwrite(str(d / "images" / f"{nama}.jpg"), img)
        (d / "labels" / f"{nama}.txt").write_text(
            "\n".join(f"{c} " + " ".join(f"{x:.6f}" for x in p) for c, p in f["poly"]) + "\n")
        n[f["split"]] = n.get(f["split"], 0) + 1
    for s in ("valid", "test"):
        (UJI / s / "data.yaml").write_text(f"path: {(UJI / s).as_posix()}\ntrain: images\nval: images\n"
                                           f"nc: 3\nnames: {NAMA}\n")
    return n


def main():
    n = siapkan()
    baris = ["# Metrik lengkap (dataset2+dataset3 lokal, label asli, imgsz 640)", "",
             f"VALID {n['valid']} foto, TEST {n['test']} foto. Pemilihan model yang benar memakai kolom VALID.", "",
             "## 1. Ringkasan mask per model", "",
             "| model | VALID mAP50 | VALID mAP50-95 | TEST mAP50 | TEST mAP50-95 | TEST P | TEST R |",
             "|---|---|---|---|---|---|---|"]
    rinci = []
    for nama, p in MODEL.items():
        m = YOLO(str(p))
        r = {s: m.val(data=str(UJI / s / "data.yaml"), split="val", imgsz=640, verbose=False, plots=False)
             for s in ("valid", "test")}
        v, t = r["valid"].seg, r["test"].seg
        baris.append(f"| {nama} | {v.map50:.1%} | {v.map:.1%} | {t.map50:.1%} | {t.map:.1%} | "
                     f"{t.mp:.1%} | {t.mr:.1%} |")
        rinci.append((nama, r["test"]))
    baris += ["", "## 2. Rincian TEST per kelas (box dan mask)", ""]
    for nama, rt in rinci:
        idx = list(rt.ap_class_index)
        baris += [f"### {nama}", "",
                  "| kelas | box P | box R | box mAP50 | box mAP50-95 | mask P | mask R | mask mAP50 | mask mAP50-95 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for i, c in enumerate(idx):
            bp, br, b50, b95 = rt.box.class_result(i)
            mp, mr, m50, m95 = rt.seg.class_result(i)
            baris.append(f"| {NAMA[c]} | {bp:.1%} | {br:.1%} | {b50:.1%} | {b95:.1%} | "
                         f"{mp:.1%} | {mr:.1%} | {m50:.1%} | {m95:.1%} |")
        baris.append(f"| **semua** | {rt.box.mp:.1%} | {rt.box.mr:.1%} | {rt.box.map50:.1%} | {rt.box.map:.1%} | "
                     f"{rt.seg.mp:.1%} | {rt.seg.mr:.1%} | {rt.seg.map50:.1%} | {rt.seg.map:.1%} |")
        baris.append("")
    (KELUAR / "LAPORAN.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    shutil.rmtree(UJI, ignore_errors=True)
    print("\n".join(baris))


if __name__ == "__main__":
    main()
