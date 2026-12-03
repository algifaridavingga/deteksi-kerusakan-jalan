"""
Uji ketahanan Run 13 (models/best.pt) terhadap kondisi lapangan yang DISIMULASIKAN pada test lokal
dataset2+dataset3 (103 foto, bagian test ADIL). Label tidak diubah, kecuali distorsi lensa lebar:
label ikut dibengkokkan dengan rumus yang sama supaya penilaian adil.

Kondisi: buram gerak (perkiraan 30 & 50 km/jam), gelap/mendung, malam + noise, silau, kompresi JPEG rendah,
distorsi lensa lebar (barrel, perkiraan kamera 120-140 derajat).
Catatan: ini simulasi, bukan rekaman asli; tujuannya melihat kondisi mana yang paling menurunkan akurasi.

Jalankan dari folder CODINGAN:  python dataset_kerja/uji_ketahanan.py
Hasil: hasil_uji/uji_ketahanan/LAPORAN.md (+ contoh.jpg)
"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import metrik_lengkap as ml   # noqa: E402

AKAR = Path(__file__).parent.parent
KELUAR = AKAR / "hasil_uji" / "uji_ketahanan"
NAMA = ["Pothole", "Crack", "Patch"]
RNG = np.random.default_rng(0)


def buram_gerak(img, k):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k          # gerak horizontal (kamera depan, getaran/lateral) + vertikal kecil
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), 80, 1.0), (k, k))
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker)


def gelap(img):
    return np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)


def malam(img):
    g = img.astype(np.float32) * 0.25 + RNG.normal(0, 8, img.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


def silau(img):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w * 0.7, h * 0.15
    blob = np.exp(-(((xx - cx) / (w * 0.45)) ** 2 + ((yy - cy) / (h * 0.45)) ** 2))
    g = img.astype(np.float32) * 0.8 + 70 + 160 * blob[..., None]
    return np.clip(g, 0, 255).astype(np.uint8)


def jpeg(img, q=15):
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(b, cv2.IMREAD_COLOR)


K_LENSA = -0.28   # barrel: r_d = r_u * (1 + K r_u^2), r ternormalisasi ke setengah diagonal


def lensa_titik(xy, w, h):
    """Petakan titik piksel dari gambar asli ke gambar terdistorsi (maju)."""
    c = np.array([w / 2, h / 2])
    s = np.hypot(w / 2, h / 2)
    p = (xy - c) / s
    r2 = (p ** 2).sum(1, keepdims=True)
    return p * (1 + K_LENSA * r2) * s + c


def lensa_gambar(img):
    """Untuk tiap piksel tujuan cari sumbernya (invers numerik r_d -> r_u)."""
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    s = np.hypot(w / 2, h / 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pd = np.stack([(xx - c[0]) / s, (yy - c[1]) / s], -1)
    rd = np.linalg.norm(pd, axis=-1)
    ru = rd.copy()
    for _ in range(20):                       # Newton: ru(1+K ru^2) = rd
        f = ru * (1 + K_LENSA * ru ** 2) - rd
        ru -= f / (1 + 3 * K_LENSA * ru ** 2)
    skala = np.where(rd > 1e-8, ru / np.maximum(rd, 1e-8), 1.0)
    src = pd * skala[..., None] * s + c
    return cv2.remap(img, src[..., 0].astype(np.float32), src[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


KONDISI = {
    "asli": None,
    "buram gerak ringan (~30 km/jam)": lambda i: buram_gerak(i, 9),
    "buram gerak berat (~50 km/jam)": lambda i: buram_gerak(i, 17),
    "gelap / mendung": gelap,
    "malam + noise kamera": malam,
    "silau matahari": silau,
    "kompresi JPEG rendah (q=15)": jpeg,
    "lensa lebar (barrel)": "lensa",
}


def buat(nama, f):
    src = ml.UJI / "test"
    d = KELUAR / "_uji" / nama.split(" ")[0].replace("/", "") / ""
    d = KELUAR / "_uji" / f"k{list(KONDISI).index(nama)}"
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    for g in sorted((src / "images").iterdir()):
        img = cv2.imread(str(g))
        h, w = img.shape[:2]
        lbl = (src / "labels" / (g.stem + ".txt")).read_text()
        if f == "lensa":
            img = lensa_gambar(img)
            baris = []
            for l in lbl.splitlines():
                p = l.split()
                if len(p) < 7:
                    continue
                xy = np.array(p[1:], np.float32).reshape(-1, 2) * [w, h]
                q = np.clip(lensa_titik(xy, w, h) / [w, h], 0, 1)
                baris.append(p[0] + " " + " ".join(f"{v:.6f}" for v in q.flatten()))
            lbl = "\n".join(baris) + "\n"
        elif f is not None:
            img = f(img)
        cv2.imwrite(str(d / "images" / g.name), img)
        (d / "labels" / (g.stem + ".txt")).write_text(lbl)
    (d / "data.yaml").write_text(f"path: {d.as_posix()}\ntrain: images\nval: images\nnc: 3\nnames: {NAMA}\n")
    return d


def main():
    n = ml.siapkan()
    shutil.rmtree(KELUAR / "_uji", ignore_errors=True)
    model = YOLO(str(AKAR / "models" / "best.pt"))
    baris = ["# Uji ketahanan Run 13 (kondisi lapangan disimulasikan)", "",
             f"Test lokal dataset2+3 ({n['test']} foto), imgsz 640, label asli (distorsi lensa: label ikut dibengkokkan).",
             "Ini SIMULASI, bukan rekaman asli: tujuannya membandingkan kondisi mana yang paling menurunkan akurasi.", "",
             "| kondisi | mAP50 mask | selisih | Pothole | Crack | Patch | mAP50 box |", "|---|---|---|---|---|---|---|"]
    dasar = None
    contoh = []
    for nama, f in KONDISI.items():
        d = buat(nama, f)
        m = model.val(data=str(d / "data.yaml"), split="val", imgsz=640, verbose=False, plots=False)
        per = dict(zip(m.ap_class_index, m.seg.ap50))
        dasar = dasar if dasar is not None else m.seg.map50
        baris.append(f"| {nama} | {m.seg.map50:.1%} | {m.seg.map50 - dasar:+.1%} | "
                     + " | ".join(f"{per.get(i, float('nan')):.1%}" for i in range(3)) + f" | {m.box.map50:.1%} |")
        print(baris[-1], flush=True)
        g = sorted((d / "images").iterdir())[60]
        im = cv2.resize(cv2.imread(str(g)), (320, 240))
        cv2.putText(im, nama[:28], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        contoh.append(im)
    while len(contoh) % 4:
        contoh.append(np.zeros_like(contoh[0]))
    cv2.imwrite(str(KELUAR / "contoh.jpg"), np.vstack([np.hstack(contoh[i:i + 4]) for i in range(0, len(contoh), 4)]))
    shutil.rmtree(KELUAR / "_uji", ignore_errors=True)
    shutil.rmtree(ml.UJI, ignore_errors=True)
    (KELUAR / "LAPORAN.md").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


if __name__ == "__main__":
    main()
