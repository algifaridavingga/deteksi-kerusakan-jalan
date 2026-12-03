"""
Akurasi Run 13 (models/best.pt) di beberapa ukuran input (imgsz) untuk memilih kompromi
kecepatan vs akurasi di Raspberry Pi. Data: VALID dan TEST lokal dataset2+dataset3, label asli.
Kecepatan laptop (CPU) diukur pada video demo.

Jalankan dari folder CODINGAN:  python dataset_kerja/akurasi_per_ukuran.py
Hasil: hasil_uji/akurasi_per_ukuran.md
"""
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import metrik_lengkap as ml   # noqa: E402

AKAR = Path(__file__).parent.parent
UKURAN = [640, 576, 512, 480, 416, 320]
sys.path.insert(0, str(AKAR / "src"))
import config  # noqa: E402


def main():
    n = ml.siapkan()
    model = YOLO(str(AKAR / "models" / "best.pt"))
    cap = cv2.VideoCapture(config.SUMBER_VIDEO)
    frame = []
    while len(frame) < 40:
        ok, f = cap.read()
        if not ok:
            break
        frame.append(f)
    baris = ["# Run 13: akurasi vs ukuran input (imgsz)", "",
             f"Lokal dataset2+3: VALID {n['valid']} foto, TEST {n['test']} foto. Kecepatan = CPU laptop, .pt, "
             "video demo 40 frame. Di Raspberry Pi (NCNN) kecepatan relatif kira-kira sebanding.", "",
             "| imgsz | VALID mAP50 mask | TEST mAP50 mask | Pothole | Crack | Patch | ms/frame laptop | relatif ke 640 |",
             "|---|---|---|---|---|---|---|---|"]
    dasar = None
    for s in UKURAN:
        v = model.val(data=str(ml.UJI / "valid" / "data.yaml"), split="val", imgsz=s, verbose=False, plots=False)
        t = model.val(data=str(ml.UJI / "test" / "data.yaml"), split="val", imgsz=s, verbose=False, plots=False)
        per = dict(zip(t.ap_class_index, t.seg.ap50))
        for f in frame[:3]:
            model(f, imgsz=s, verbose=False)
        t0 = time.time()
        for f in frame:
            model(f, imgsz=s, verbose=False)
        ms = (time.time() - t0) / len(frame) * 1000
        dasar = dasar or ms
        baris.append(f"| {s} | {v.seg.map50:.1%} | {t.seg.map50:.1%} | "
                     + " | ".join(f"{per.get(i, float('nan')):.1%}" for i in range(3))
                     + f" | {ms:.0f} | {ms / dasar:.2f}x |")
        print(baris[-1], flush=True)
    import shutil
    shutil.rmtree(ml.UJI, ignore_errors=True)
    (AKAR / "hasil_uji" / "akurasi_per_ukuran.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


if __name__ == "__main__":
    main()
