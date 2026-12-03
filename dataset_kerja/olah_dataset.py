"""Olah dataset mentah (dataset2-5 dari Roboflow) jadi satu dataset bersih 3 kelas.

Langkah:
1. Petakan kelas asli -> Pothole / Crack / Patch, label non-polygon dan kelas lain dibuang.
2. Kelompokkan foto kembar: salinan augmentasi Roboflow (nama sama sebelum ".rf.")
   dan foto yang mirip (dHash) walau beda dataset.
3. Satu kelompok = satu split, supaya tidak ada foto yang bocor dari train ke valid/test.
   Kelompok yang punya anggota di train masuk train semua (test lama tidak pernah dipakai training).
4. Valid/test hanya menyimpan satu foto per kelompok (tidak dihitung dobel).
5. Polygon Crack yang putih DAN lebih terang dari aspal sekitarnya (kemungkinan marka) dibuang.
   Retak asli lebih gelap dari sekitarnya, jadi retak di beton terang/foto silau tidak ikut terbuang.
6. Label Crack/Pothole berbentuk kotak (bounding box yang diubah jadi polygon) dibuang dan
   areanya di foto ditutup abu-abu: mask kotak mengajari model bentuk yang salah, dan kalau labelnya
   saja yang dibuang, kerusakan di area itu malah dianggap "bukan kerusakan". Label lain tetap dipakai.
8. dataset5 (1 video) dan dataset4 (1 kamera, 2 menit) = frame berurutan; split acak bawaan
   Roboflow membuat frame test bersebelahan dengan frame train. Split-nya diganti per potongan
   video (VIDEO_DS), dan frame di dekat batas potongan valid/test dibuang supaya ada jarak.
7. Foto berlabel kosong (jalan tanpa kerusakan) dipakai sebagai foto negatif/background:
   frame gelap dibuang, yang mirip satu sama lain hanya diambil satu, maksimal ~10% per split.

Jalankan dari folder CODINGAN:  python dataset_kerja/olah_dataset.py
Hasil: dataset_kerja/bersih/ (format YOLO) + dataset_kerja/laporan/
"""
import csv
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

DASAR = Path(__file__).parent
MENTAH = DASAR / "mentah"
BERSIH = DASAR / "bersih"
LAPORAN = DASAR / "laporan"

NAMA = ["Pothole", "Crack", "Patch"]
PETA = {"lubang": 0, "pothole": 0,
        "retak buaya": 1, "retak memanjang": 1, "alligator crack": 1,
        "longitudinal crack": 1, "transverse crack": 1, "road crack": 1,
        "cracks": 1, "crack": 1,
        "tambalan": 2, "road patch": 2}
CADANGAN = {"dataset2": ["Alur", "Bleding", "Kertas", "Lubang", "Pelepasan butiran",
                         "Retak Buaya", "Retak Memanjang", "Tambalan"]}
DATASET = ["dataset2", "dataset3", "dataset4", "dataset5"]

BATAS_HASH = 5               # beda bit dHash <= ini dianggap foto yang sama
MARKA_V, MARKA_S, MARKA_PROP = 180, 40, 0.4   # sama dengan filter marka di config.py
MARKA_KONTRAS = 25           # mask harus lebih terang dari sekitarnya minimal segini (nilai V)
BUANG_KOTAK = {0, 1}         # kelas yang labelnya tidak boleh kotak (Pothole, Crack); Patch boleh
GELAP_MAKS = 40              # foto negatif dengan rata-rata kecerahan di bawah ini dibuang
BATAS_HASH_NEGATIF = 12      # foto negatif yang beda dHash-nya <= ini dianggap sama (frame macet dll.)
PROPORSI_NEGATIF = 0.10      # jumlah foto negatif maksimal per split, relatif ke foto berlabel
ABU = (114, 114, 114)        # warna penutup area label kotak (sama dengan warna padding YOLO)
URUTAN_SPLIT = {"train": 0, "valid": 1, "test": 2}
# Dataset yang isinya frame video berurutan: (pola nomor frame, panjang potongan, frame yang dibuang
# di tepi potongan valid/test, potongan ke-n untuk valid, potongan ke-n untuk test)
VIDEO_DS = {
    # 1 video, ~3900 frame. Potongan 4-5 = macet yang mirip satu sama lain, jadi tidak dipilih
    "dataset5": (r"_mp4-(\d+)_jpg", 300, 30, {2}, {9}),
    # 1 kamera, 2 menit rekaman (nomor capture ~3290-3800)
    "dataset4": (r"_capt(\d+)_", 50, 8, {68, 74}, {71, 76}),
}
norm = lambda s: str(s).lower().replace("-", " ").replace("_", " ").strip()


def dhash(img):
    kecil = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8))
    bit = (kecil[:, 1:] > kecil[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bit), 2)


def nama_kelas(ds):
    yml = MENTAH / ds / "data.yaml"
    if yml.exists():
        names = yaml.safe_load(open(yml))["names"]
        return [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    return CADANGAN[ds]


def cek_marka(img, hsv, poly):
    """Kembalikan (proporsi piksel putih, selisih terang mask vs sekitarnya)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    pts = (np.array(poly, np.float32).reshape(-1, 2) * [w, h]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    if mask.sum() == 0:
        return 0.0, 0.0
    cincin = cv2.dilate(mask, np.ones((25, 25), np.uint8)) - mask
    putih = (hsv[..., 2] >= MARKA_V) & (hsv[..., 1] <= MARKA_S) & (mask > 0)
    kontras = hsv[..., 2][mask > 0].mean() - (hsv[..., 2][cincin > 0].mean() if cincin.any() else 0)
    return putih.sum() / mask.sum(), kontras


def kotak(poly):
    pts = np.array(poly).reshape(-1, 2).round(3)
    return len(pts) <= 5 and len(np.unique(pts[:, 0])) <= 2 and len(np.unique(pts[:, 1])) <= 2


def baca_semua():
    foto = []
    for ds in DATASET:
        names = nama_kelas(ds)
        mp = {i: PETA[norm(n)] for i, n in enumerate(names) if norm(n) in PETA}
        print(f"{ds}: " + ", ".join(f"{n}->{NAMA[mp[i]] if i in mp else 'buang'}"
                                    for i, n in enumerate(names)))
        tanpa_test = not (MENTAH / ds / "test" / "images").exists()
        for split in ["train", "valid", "test"]:
            for k, img in enumerate(sorted((MENTAH / ds / split / "images").glob("*.*"))):
                # sama dengan notebook: dataset tanpa test -> separuh valid jadi test
                asal = "test" if (tanpa_test and split == "valid" and k % 2) else split
                if ds in VIDEO_DS:
                    pola, potongan, jarak, p_valid, p_test = VIDEO_DS[ds]
                    m = re.search(pola, img.name)
                    if m:
                        frame = int(m.group(1))
                        ke = frame // potongan
                        asal = "test" if ke in p_test else "valid" if ke in p_valid else "train"
                        if asal != "train" and not jarak <= frame % potongan < potongan - jarak:
                            continue   # terlalu dekat dengan frame train
                lbl = MENTAH / ds / split / "labels" / (img.stem + ".txt")
                poly, dibuang = [], Counter()
                kosong = lbl.exists() and not lbl.read_text().strip()
                if lbl.exists():
                    for l in lbl.read_text().splitlines():
                        p = l.split()
                        if not p:
                            continue
                        c = int(p[0])
                        if c not in mp:
                            dibuang["kelas lain"] += 1
                        elif len(p) < 7:
                            dibuang["bukan polygon"] += 1
                        else:
                            poly.append((mp[c], [float(x) for x in p[1:]]))
                foto.append({"ds": ds, "split_asal": asal, "path": img, "poly": poly, "kosong": kosong,
                             "dibuang": dibuang, "sumber": f"{ds}/{img.name.split('.rf.')[0]}"})
    return foto


class Kelompok:
    def __init__(self, n):
        self.induk = list(range(n))

    def cari(self, i):
        while self.induk[i] != i:
            self.induk[i] = self.induk[self.induk[i]]
            i = self.induk[i]
        return i

    def gabung(self, a, b):
        self.induk[self.cari(a)] = self.cari(b)


def main():
    foto = baca_semua()
    print(f"\nTotal foto mentah: {len(foto)}")

    # ---- baca gambar: dHash + cek polygon marka ----
    marka = []
    for i, f in enumerate(foto):
        img = cv2.imread(str(f["path"]))
        f["ukuran"] = img.shape[1], img.shape[0]
        f["hash"] = dhash(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        f["gelap"] = hsv[..., 2].mean() < GELAP_MAKS
        f["kotak"] = [p for c, p in f["poly"] if c in BUANG_KOTAK and kotak(p)]
        if f["kotak"]:
            f["dibuang"]["label kotak (area ditutup abu-abu)"] += len(f["kotak"])
        simpan = []
        for c, p in f["poly"]:
            if c in BUANG_KOTAK and kotak(p):
                continue
            if c == 1:
                prop, kontras = cek_marka(img, hsv, p)
                if prop >= MARKA_PROP and kontras >= MARKA_KONTRAS:
                    marka.append((f, p, prop))
                    f["dibuang"]["crack putih & terang (marka?)"] += 1
                    continue
            simpan.append((c, p))
        f["poly"] = simpan
        if i % 1000 == 0:
            print(f"  dibaca {i}/{len(foto)}")

    # ---- kelompokkan foto kembar ----
    kel = Kelompok(len(foto))
    per_sumber = defaultdict(list)
    for i, f in enumerate(foto):
        per_sumber[f["sumber"]].append(i)
    for idx in per_sumber.values():
        for j in idx[1:]:
            kel.gabung(idx[0], j)
    # dHash: bandingkan per potongan 16 bit (kalau beda <= 5 bit, minimal satu potongan pasti sama)
    hs = np.array([f["hash"] for f in foto], dtype=np.uint64)
    kembar_hash = 0
    for pot in range(4):
        ember = defaultdict(list)
        for i, h in enumerate(hs):
            ember[(int(h) >> (16 * pot)) & 0xFFFF].append(i)
        for idx in ember.values():
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    i, j = idx[a], idx[b]
                    if bin(int(hs[i]) ^ int(hs[j])).count("1") <= BATAS_HASH and kel.cari(i) != kel.cari(j):
                        kel.gabung(i, j)
                        kembar_hash += 1
    grup = defaultdict(list)
    for i in range(len(foto)):
        grup[kel.cari(i)].append(i)

    # ---- tentukan split per kelompok ----
    bocor = Counter()
    lintas_ds = 0
    for anggota in grup.values():
        splits = {foto[i]["split_asal"] for i in anggota}
        if len({foto[i]["ds"] for i in anggota}) > 1:
            lintas_ds += 1
        if len(splits) > 1:
            bocor[" + ".join(sorted(splits, key=URUTAN_SPLIT.get))] += 1
        tujuan = min(splits, key=URUTAN_SPLIT.get)
        if all(foto[i]["kosong"] for i in anggota):
            # foto negatif: cukup satu per kelompok, frame gelap/rusak tidak dipakai
            anggota = [i for i in anggota if not foto[i]["gelap"]][:1]
        elif tujuan != "train":
            # valid/test: satu foto per kelompok, pilih yang labelnya paling banyak
            anggota = [max(anggota, key=lambda i: len(foto[i]["poly"]))]
        for i in anggota:
            foto[i]["split"] = tujuan

    # ---- foto negatif: buang yang mirip satu sama lain, batasi jumlahnya ----
    rng = np.random.default_rng(0)
    for s in ["train", "valid", "test"]:
        neg = [i for i, f in enumerate(foto) if f.get("split") == s and f["kosong"]]
        pos = sum(1 for f in foto if f.get("split") == s and f["poly"])
        rng.shuffle(neg)
        pilih = []
        for i in neg:
            if all(bin(foto[i]["hash"] ^ foto[j]["hash"]).count("1") > BATAS_HASH_NEGATIF for j in pilih):
                pilih.append(i)
        pilih = set(pilih[:int(pos * PROPORSI_NEGATIF)])
        for i in neg:
            if i not in pilih:
                del foto[i]["split"]

    # ---- tulis dataset bersih ----
    shutil.rmtree(BERSIH, ignore_errors=True)
    stat = Counter()
    for f in foto:
        if "split" not in f:
            alasan = "negatif mirip/gelap/lewat batas 10%" if f["kosong"] else "kembar di valid/test"
            stat[(f["ds"], "dibuang", alasan)] += 1
            continue
        if not f["poly"] and not f["kosong"]:
            stat[(f["ds"], "dibuang", "tanpa label terpakai")] += 1
            continue
        s = f["split"]
        (BERSIH / s / "images").mkdir(parents=True, exist_ok=True)
        (BERSIH / s / "labels").mkdir(parents=True, exist_ok=True)
        nama = f"{f['ds']}_{f['path'].stem}"
        if f["kotak"]:
            img = cv2.imread(str(f["path"]))
            h, w = img.shape[:2]
            for p in f["kotak"]:
                pts = np.array(p).reshape(-1, 2) * [w, h]
                (x1, y1), (x2, y2) = pts.min(0).astype(int), pts.max(0).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), ABU, -1)
            cv2.imwrite(str(BERSIH / s / "images" / (nama + f["path"].suffix)), img)
            stat[(f["ds"], s, "ditutup")] += 1
        else:
            shutil.copy(f["path"], BERSIH / s / "images" / (nama + f["path"].suffix))
        (BERSIH / s / "labels" / (nama + ".txt")).write_text(
            "\n".join(f"{c} " + " ".join(f"{x:.6f}" for x in p) for c, p in f["poly"]))
        stat[(f["ds"], s, "gambar")] += 1
        stat[("TOTAL", s, "gambar")] += 1
        if f["kosong"]:
            stat[(f["ds"], s, "negatif")] += 1
            stat[("TOTAL", s, "negatif")] += 1
        for c, _ in f["poly"]:
            stat[(f["ds"], s, NAMA[c])] += 1
            stat[("TOTAL", s, NAMA[c])] += 1
    (BERSIH / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: 3\nnames: {NAMA}\n")

    # ---- laporan ----
    LAPORAN.mkdir(exist_ok=True)
    with open(LAPORAN / "daftar_foto.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "file", "split_asal", "split_baru", "kelompok", "pothole", "crack", "patch", "dibuang"])
        for g, anggota in grup.items():
            for i in anggota:
                f = foto[i]
                n = Counter(c for c, _ in f["poly"])
                w.writerow([f["ds"], f["path"].name, f["split_asal"], f.get("split", "-"), g,
                            n[0], n[1], n[2], "; ".join(f"{k}={v}" for k, v in f["dibuang"].items())])
    buang = Counter()
    for f in foto:
        for k, v in f["dibuang"].items():
            buang[(f["ds"], k)] += v

    baris = ["# Laporan olah dataset", "",
             f"- Foto mentah: {len(foto)}",
             f"- Kelompok foto unik: {len(grup)}",
             f"- Pasangan kembar ditemukan lewat dHash (di luar salinan augmentasi): {kembar_hash}",
             f"- Kelompok yang berisi foto dari >1 dataset: {lintas_ds}",
             f"- Polygon Crack dibuang karena mayoritas putih (kemungkinan marka): {len(marka)}", "",
             "## Kebocoran di split asli (kelompok yang sama ada di beberapa split)", ""]
    baris += [f"- {k}: {v} kelompok" for k, v in sorted(bocor.items())] or ["- tidak ada"]
    baris += ["", "## Label yang dibuang", "", "| dataset | alasan | jumlah |", "|---|---|---|"]
    baris += [f"| {d} | {k} | {v} |" for (d, k), v in sorted(buang.items())]
    baris += ["", "## Isi dataset bersih", "",
              "Kolom negatif = foto jalan tanpa kerusakan (label kosong), sudah termasuk di kolom gambar.", "",
              "| dataset | split | gambar | negatif | Pothole | Crack | Patch |",
              "|---|---|---|---|---|---|---|"]
    for d in DATASET + ["TOTAL"]:
        for s in ["train", "valid", "test"]:
            if stat[(d, s, "gambar")]:
                baris.append(f"| {d} | {s} | {stat[(d, s, 'gambar')]} | {stat[(d, s, 'negatif')]} | "
                             + " | ".join(str(stat[(d, s, n)]) for n in NAMA) + " |")
    baris += ["", "## Foto yang tidak masuk", "", "| dataset | alasan | jumlah |", "|---|---|---|"]
    baris += [f"| {d} | {k} | {v} |" for (d, s, k), v in sorted(stat.items()) if s == "dibuang"]
    (LAPORAN / "LAPORAN.md").write_text("\n".join(baris) + "\n", encoding="utf-8")

    # contoh polygon marka yang dibuang (untuk dicek manual)
    contoh = []
    for f, p, prop in sorted(marka, key=lambda x: -x[2])[:24]:
        img = cv2.imread(str(f["path"]))
        h, w = img.shape[:2]
        pts = (np.array(p).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 255), 2)
        img = cv2.resize(img, (320, 320))
        cv2.putText(img, f"{f['ds']} {prop:.0%}", (5, 20), 0, 0.6, (0, 255, 255), 2)
        contoh.append(img)
    if contoh:
        while len(contoh) % 6:
            contoh.append(np.zeros_like(contoh[0]))
        cv2.imwrite(str(LAPORAN / "contoh_marka_dibuang.jpg"),
                    np.vstack([np.hstack(contoh[r:r + 6]) for r in range(0, len(contoh), 6)]))
    print("\n".join(baris))


if __name__ == "__main__":
    main()
