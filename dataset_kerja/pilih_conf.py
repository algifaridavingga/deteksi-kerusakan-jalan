"""
Pilih ambang conf untuk metrik piksel secara sah: dipilih di set VALID, lalu dilaporkan di set TEST.
Grup = dataset2 + dataset3 (bagian ADIL yang ada di lokal). Label tidak diubah.

Jalankan dari folder CODINGAN:  python dataset_kerja/pilih_conf.py
Hasil: hasil_uji/metrik_alternatif/PILIH_CONF.md
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import analisis_crack as ac   # noqa: E402

AKAR = Path(__file__).parent.parent
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else AKAR / "models" / "best.pt"
KELUAR = AKAR / "hasil_uji" / "metrik_alternatif"
NAMA = ["Pothole", "Crack", "Patch"]
DS = ("dataset2", "dataset3")
AMBANG = [round(x, 2) for x in np.arange(0.10, 0.71, 0.05)]
KELAS = [0, 1, 2, "semua"]


def ambil(split):
    isi = []
    for f in ac.baca():
        if f["split"] == split and f["ds"] in DS:
            img = cv2.imread(str(f["path"]))
            ac.bersihkan_marka(f, img)
            if f["poly"]:
                isi.append((f, img))
    return isi


def hitung(model, isi):
    """Satu kali prediksi (conf 0.05), lalu hitung TP/FP/FN piksel untuk tiap ambang."""
    tp, fp, fn = (defaultdict(int) for _ in range(3))
    for f, img in isi:
        h, w = img.shape[:2]
        gt = {c: np.zeros((h, w), bool) for c in range(3)}
        for c, p in f["poly"]:
            gt[c] |= ac.mask_poly(p, w, h)
        gt["semua"] = gt[0] | gt[1] | gt[2]
        r = model.predict(img, conf=0.05, imgsz=640, verbose=False, retina_masks=True)[0]
        pred = []
        if r.masks is not None:
            for m, c, s in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy()):
                pred.append((cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5, c, s))
        for t in AMBANG:
            pr = {c: np.zeros((h, w), bool) for c in range(3)}
            for m, c, s in pred:
                if s >= t:
                    pr[c] |= m
            pr["semua"] = pr[0] | pr[1] | pr[2]
            for c in KELAS:
                tp[(t, c)] += (gt[c] & pr[c]).sum()
                fp[(t, c)] += (~gt[c] & pr[c]).sum()
                fn[(t, c)] += (gt[c] & ~pr[c]).sum()
    f1 = {k: 2 * tp[k] / max(2 * tp[k] + fp[k] + fn[k], 1) for k in tp}
    iou = {k: tp[k] / max(tp[k] + fp[k] + fn[k], 1) for k in tp}
    return f1, iou


def main():
    model = YOLO(str(MODEL))
    valid, test = ambil("valid"), ambil("test")
    print(f"valid {len(valid)} foto, test {len(test)} foto")
    f1v, _ = hitung(model, valid)
    f1t, iout = hitung(model, test)
    baris = ["# Pemilihan ambang conf (metrik piksel)", "",
             f"Model {MODEL.name} (Run I). Grup dataset2+dataset3. Ambang dipilih di VALID ({len(valid)} foto), "
             f"dilaporkan di TEST ({len(test)} foto). Label asli.", "",
             "## F1 piksel per ambang (valid / test)", "",
             "| conf | " + " | ".join(NAMA + ["1 kelas"]) + " |", "|---" * 5 + "|"]
    for t in AMBANG:
        baris.append(f"| {t:.2f} | " + " | ".join(f"{f1v[(t, c)]:.1%} / {f1t[(t, c)]:.1%}" for c in KELAS) + " |")
    baris += ["", "## Hasil akhir (ambang terbaik dari valid, diterapkan di test)", "",
              "| kelas | conf terpilih | F1 valid | F1 test | IoU test |", "|---|---|---|---|---|"]
    for c in KELAS:
        t = max(AMBANG, key=lambda x: f1v[(x, c)])
        nama = NAMA[c] if c != "semua" else "1 kelas (Kerusakan)"
        baris.append(f"| {nama} | {t:.2f} | {f1v[(t, c)]:.1%} | {f1t[(t, c)]:.1%} | {iout[(t, c)]:.1%} |")
    KELUAR.mkdir(parents=True, exist_ok=True)
    akhiran = "" if len(sys.argv) < 2 else "_" + MODEL.parent.name
    (KELUAR / f"PILIH_CONF{akhiran}.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


if __name__ == "__main__":
    main()
