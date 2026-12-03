"""
Ukur kecepatan model di Raspberry Pi (atau laptop) memakai video demo.

Contoh:
    python raspi/ukur_fps.py                                   # models/best.pt + versi NCNN-nya
    python raspi/ukur_fps.py models/best.pt models/best_runH.pt  # bandingkan beberapa model
    python raspi/ukur_fps.py --frame 200

Syarat model dipakai (keputusan 2026-10-31): >= 2 FPS di Pi 4B, NCNN, imgsz 640.
Hasil juga ditulis ke hasil_uji/ukur_fps_<host>.csv.
"""
import argparse
import csv
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))
import config  # noqa: E402

BATAS_FPS = 2.0


def suhu():
    try:
        return float(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return None


def throttle():
    """0x0 = aman; selain itu Pi pernah kepanasan / tegangan kurang (lihat dokumentasi vcgencmd)."""
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                              text=True).stdout.strip().split("=")[-1]
    except OSError:
        return "-"


def daftar_model(args):
    """Daftar (path model, imgsz). NCNN dibekukan pada satu imgsz saat export, jadi tiap ukuran
    selain bawaan diexport ke folder sendiri: <nama>_<imgsz>_ncnn_model."""
    import shutil
    model = [Path(m) for m in args.model] or [AKAR / "models" / "best.pt"]
    hasil = []
    for m in model:
        for sz in args.imgsz:
            hasil.append((m, sz))
            if m.suffix != ".pt" or args.tanpa_ncnn:
                continue
            bawaan = m.with_name(m.stem + "_ncnn_model")
            # nama harus berakhiran _ncnn_model supaya dikenali ultralytics
            ncnn = bawaan if sz == config.UKURAN_INPUT_MODEL else m.with_name(f"{m.stem}_{sz}_ncnn_model")
            if not ncnn.exists():
                print(f"Export {m.name} ke NCNN imgsz {sz} ...")
                cadangan = None
                if ncnn != bawaan and bawaan.exists():   # jangan timpa NCNN bawaan (640)
                    cadangan = bawaan.with_name(bawaan.name + "_simpan")
                    bawaan.rename(cadangan)
                YOLO(str(m)).export(format="ncnn", imgsz=sz)
                if ncnn != bawaan:
                    shutil.move(str(bawaan), str(ncnn))
                    if cadangan:
                        cadangan.rename(bawaan)
            hasil.append((ncnn, sz))
    return hasil


def baca_frame(n):
    cap = cv2.VideoCapture(config.SUMBER_VIDEO)
    frame = []
    while len(frame) < n:
        ok, f = cap.read()
        if not ok:
            break
        frame.append(f)
    cap.release()
    assert frame, f"Video tidak terbaca: {config.SUMBER_VIDEO}"
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="*", help="file .pt atau folder *_ncnn_model")
    ap.add_argument("--frame", type=int, default=100)
    ap.add_argument("--tanpa-ncnn", action="store_true")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[config.UKURAN_INPUT_MODEL],
                    help="mis. --imgsz 640 480 416 (akurasi per ukuran: hasil_uji/akurasi_per_ukuran.md)")
    args = ap.parse_args()

    frame = baca_frame(args.frame)
    print(f"{len(frame)} frame dari {Path(config.SUMBER_VIDEO).name}, imgsz {args.imgsz}\n")
    baris = []
    for m, sz in daftar_model(args):
        model = YOLO(str(m), task="segment")
        for f in frame[:5]:   # pemanasan
            model(f, imgsz=sz, verbose=False)
        t0, s0 = time.time(), suhu()
        for f in frame:
            model(f, imgsz=sz, conf=config.CONF_MINIMAL, verbose=False)
        ms = (time.time() - t0) / len(frame) * 1000
        fps = 1000 / ms
        nama = f"{m.name} @{sz}"
        baris.append({"model": nama, "ms_per_frame": round(ms, 1), "fps": round(fps, 2),
                      "lolos_2fps": fps >= BATAS_FPS, "suhu_awal": s0, "suhu_akhir": suhu(),
                      "throttled": throttle()})
        print(f"{nama:34s} {ms:7.1f} ms  {fps:5.2f} FPS  {'LOLOS' if fps >= BATAS_FPS else 'TIDAK LOLOS'}"
              f"  suhu {s0} -> {suhu()} C  throttled {throttle()}")

    # Perkiraan FPS gabungan (ensemble) semua model yang diberikan: waktu per frame = jumlah waktu tiap model.
    # Contoh opsi I+E:  python raspi/ukur_fps.py models/best.pt models/best_runE.pt
    for sz in args.imgsz:
      for jenis, cocok in [("NCNN", lambda b: "_ncnn" in b["model"]),
                           ("pt", lambda b: ".pt @" in b["model"])]:
        isi = [b for b in list(baris) if cocok(b) and b["model"].endswith(f"@{sz}")
               and not b["model"].startswith("gabungan")]
        if len(isi) >= 2:
            ms = sum(b["ms_per_frame"] for b in isi)
            fps = 1000 / ms
            nama = "gabungan " + "+".join(b["model"] for b in isi)
            baris.append({"model": nama, "ms_per_frame": round(ms, 1), "fps": round(fps, 2),
                          "lolos_2fps": fps >= BATAS_FPS, "suhu_awal": None, "suhu_akhir": None,
                          "throttled": "-"})
            print(f"{'gabungan ' + jenis:28s} {ms:7.1f} ms  {fps:5.2f} FPS  "
                  f"{'LOLOS' if fps >= BATAS_FPS else 'TIDAK LOLOS'}  ({nama})")

    keluar = AKAR / "hasil_uji" / f"ukur_fps_{platform.node()}.csv"
    keluar.parent.mkdir(exist_ok=True)
    with open(keluar, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    print(f"\nTersimpan: {keluar}")


if __name__ == "__main__":
    main()
