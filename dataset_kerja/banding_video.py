"""
Bandingkan beberapa model di video dashcam (tanpa label): jumlah deteksi per kelas, confidence,
frame yang terdeteksi, dan gambar banding berdampingan untuk dicek mata.

Contoh (dari folder CODINGAN):
    python dataset_kerja/banding_video.py --model E=models/best.pt H=kaggle/_upload/best-runh/best_runH.pt
Hasil: hasil_uji/banding_video/mentah atau /tersaring (RINGKASAN.md + <video>_banding.jpg)
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))
import config  # noqa: E402
from detect import saring_deteksi  # noqa: E402

KELUAR = AKAR / "hasil_uji" / "banding_video"
VIDEO = [AKAR / "videos" / "demo_jatim.mp4",
         AKAR / "_arsip" / "videos_lama_20261029" / "uji_jatim.mp4",
         AKAR / "_arsip" / "videos_lama_20261029" / "uji_video2.mp4"]
WARNA = {0: (0, 0, 255), 1: (0, 200, 255), 2: (255, 120, 0)}


def gambar(frame, r, judul):
    out = frame.copy()
    if r.masks is not None:
        h, w = out.shape[:2]
        for mk, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            m = cv2.resize(mk, (w, h)) > 0.5
            out[m] = (0.5 * out[m] + 0.5 * np.array(WARNA[c])).astype(np.uint8)
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int),
                           r.boxes.conf.cpu().numpy()):
            cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), WARNA[c], 2)
            cv2.putText(out, f"{config.KELAS_MODEL[c]} {s:.2f}", (b[0], max(b[1] - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WARNA[c], 2)
    cv2.putText(out, judul, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    return cv2.resize(out, (640, 360))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="NAMA=path.pt")
    ap.add_argument("--video", nargs="*", default=[str(v) for v in VIDEO])
    ap.add_argument("--tiap-detik", type=float, default=1.0, help="ambil 1 frame tiap N detik")
    ap.add_argument("--saring", action="store_true", help="pakai ROI + filter marka seperti detect.py")
    args = ap.parse_args()
    model = {n: YOLO(p) for n, p in (m.split("=", 1) for m in args.model)}
    keluar = KELUAR / ("tersaring" if args.saring else "mentah")
    keluar.mkdir(parents=True, exist_ok=True)

    L = ["# Banding model di video (tanpa label)", "",
         f"1 frame tiap {args.tiap_detik} detik, conf {config.CONF_MINIMAL}, imgsz {config.UKURAN_INPUT_MODEL}, "
         + ("dengan ROI + filter marka seperti detect.py." if args.saring else "tanpa ROI/filter marka (output model mentah)."), ""]
    for v in map(Path, args.video):
        if not v.exists():
            print("lewati, tidak ada:", v)
            continue
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        langkah = max(int(fps * args.tiap_detik), 1)
        stat = {n: {"kelas": Counter(), "conf": [], "frame": 0} for n in model}
        beda = []   # (selisih jumlah deteksi, panel)
        i, n_frame = 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % langkah == 0:
                n_frame += 1
                hasil = {n: m(f, imgsz=config.UKURAN_INPUT_MODEL, conf=config.CONF_MINIMAL, verbose=False)[0]
                         for n, m in model.items()}
                if args.saring:
                    hasil = {n: saring_deteksi(r) for n, r in hasil.items()}
                jumlah = []
                for n, r in hasil.items():
                    cls = r.boxes.cls.cpu().numpy().astype(int)
                    stat[n]["kelas"].update(cls.tolist())
                    stat[n]["conf"] += r.boxes.conf.cpu().numpy().tolist()
                    stat[n]["frame"] += len(cls) > 0
                    jumlah.append(len(cls))
                if max(jumlah) > 0:
                    panel = np.hstack([gambar(f, r, f"{n}  t={i / fps:.0f}s") for n, r in hasil.items()])
                    beda.append((max(jumlah) - min(jumlah), i, panel))
            i += 1
        cap.release()
        # 8 frame dengan beda jumlah deteksi terbesar antar model
        beda.sort(key=lambda x: (-x[0], x[1]))
        pilih = sorted(beda[:8], key=lambda x: x[1])
        if pilih:
            cv2.imwrite(str(keluar / f"{v.stem}_banding.jpg"), np.vstack([p for _, _, p in pilih]))
        L += [f"## {v.name} ({n_frame} frame diuji)", "",
              "| model | frame ada deteksi | Pothole | Crack | Patch | conf rata2 |", "|---|---|---|---|---|---|"]
        for n, s in stat.items():
            c = s["kelas"]
            L.append(f"| {n} | {s['frame']} ({s['frame'] / max(n_frame, 1):.0%}) | {c[0]} | {c[1]} | {c[2]} | "
                     f"{np.mean(s['conf']) if s['conf'] else 0:.2f} |")
        L.append("")
        print("\n".join(L[-len(stat) - 4:]))
    (keluar / "RINGKASAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
