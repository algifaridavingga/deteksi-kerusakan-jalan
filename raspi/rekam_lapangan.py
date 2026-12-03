"""
Perekam uji lapangan (bahan Bab 4): kamera + deteksi + GPS + kinerja, semuanya disimpan ke satu folder.

Dipakai saat uji jalan pakai motor. Satu kali jalan = satu skenario (mis. ruas 1, 30 km/jam).

Contoh di Raspberry Pi (kamera CM3 + GPS Neo-6M + kirim ke dashboard):
    python raspi/rekam_lapangan.py --skenario ruas1_30kmj --sumber picamera --gps serial --kirim
Contoh di laptop (uji alur, video demo + GPS simulasi, 300 frame):
    python raspi/rekam_lapangan.py --skenario coba --maks-frame 300

Hentikan dengan Ctrl+C (data tetap tersimpan). Hasil di hasil_uji/lapangan/<tanggal_jam>_<skenario>/:
    frames.csv         satu baris per frame: waktu, GPS, kecepatan, inferensi ms, deteksi
    deteksi.csv        satu baris per deteksi (jenis, conf, luas, kotak, posisi) -> bahan P/R lapangan
    deteksi/           gambar beranotasi + mentah saat ada deteksi (maks 1 per DETIK_ANTAR_SIMPAN)
    sampel/            frame mentah tiap --sampel-detik (termasuk yang TANPA deteksi -> untuk hitung recall)
    video_mentah.mp4   (opsional --video) rekaman tanpa anotasi untuk diuji ulang di laptop
    ringkasan.json     dibuat otomatis saat selesai; olah lebih lanjut dengan raspi/olah_lapangan.py
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))

DETIK_ANTAR_SIMPAN = 1.0   # gambar deteksi disimpan paling sering 1 per detik (hemat microSD)


def baca_argumen():
    p = argparse.ArgumentParser(description="Perekam uji lapangan")
    p.add_argument("--skenario", required=True, help="nama singkat, mis. ruas1_30kmj")
    p.add_argument("--sumber", default=None, help='"picamera", 0 (USB), atau path video; default config')
    p.add_argument("--gps", choices=["serial", "simulasi"], default=None, help="default config.GPS_MODE")
    p.add_argument("--port-gps", default=None, help="mis. /dev/serial0 (Pi) atau COM3 (Windows)")
    p.add_argument("--kirim", action="store_true", help="juga kirim temuan ke server dashboard (seperti detect.py)")
    p.add_argument("--tanpa-deteksi", action="store_true", help="hanya rekam kamera+GPS (paling ringan)")
    p.add_argument("--video", action="store_true", help="simpan video_mentah.mp4")
    p.add_argument("--sampel-detik", type=float, default=2.0, help="simpan frame mentah tiap N detik (0 = mati)")
    p.add_argument("--maks-frame", type=int, default=0, help="berhenti setelah N frame (0 = sampai Ctrl+C)")
    p.add_argument("--durasi", type=float, default=0, help="berhenti setelah N detik (0 = sampai Ctrl+C)")
    p.add_argument("--conf", type=float, default=None, help="ambang confidence (default config.CONF_MINIMAL)")
    return p.parse_args()


def suhu_cpu():
    try:
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        return None


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                              timeout=2).stdout.strip().split("=")[-1]
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    arg = baca_argumen()
    # Pilihan dari argumen dipasang ke lingkungan SEBELUM config dibaca
    if arg.sumber is not None:
        os.environ["SUMBER_VIDEO"] = arg.sumber
    if arg.gps is not None:
        os.environ["GPS_MODE"] = arg.gps
    if arg.port_gps is not None:
        os.environ["GPS_PORT"] = arg.port_gps

    import config
    from gps import buat_gps
    from kamera import adalah_kamera, buka_sumber

    conf_min = arg.conf if arg.conf is not None else config.CONF_MINIMAL
    config.CONF_MINIMAL = conf_min

    folder = AKAR / "hasil_uji" / "lapangan" / f"{datetime.now():%Y%m%d_%H%M%S}_{arg.skenario}"
    (folder / "deteksi").mkdir(parents=True, exist_ok=True)
    if arg.sampel_detik > 0:
        (folder / "sampel").mkdir(exist_ok=True)

    model = None
    if not arg.tanpa_deteksi:
        import detect
        model = detect.load_model()
    cap = buka_sumber()
    langsung = adalah_kamera()
    gps = buat_gps()
    pengirim = None
    if arg.kirim:
        from pengirim import Pengirim
        pengirim = Pengirim()

    info = {
        "skenario": arg.skenario, "mulai": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "mesin": platform.machine(), "model": os.path.basename(config.MODEL_PATH),
        "imgsz": config.UKURAN_INPUT_MODEL, "conf": conf_min, "sumber": str(config.SUMBER_VIDEO),
        "gps_mode": config.GPS_MODE, "roi": config.ROI if config.PAKAI_ROI else None,
        "filter_marka": config.PAKAI_FILTER_MARKA, "kirim": arg.kirim,
        "kamera_resolusi": config.KAMERA_RESOLUSI if langsung else None,
        "throttled_awal": throttled(),
    }
    (folder / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    f_frame = open(folder / "frames.csv", "w", newline="", encoding="utf-8")
    w_frame = csv.writer(f_frame)
    w_frame.writerow(["frame", "waktu", "t_detik", "lat", "lon", "kecepatan_kmj", "satelit", "hdop",
                      "status_gps", "ambil_ms", "inferensi_ms", "n_deteksi", "jenis", "suhu_cpu"])
    f_det = open(folder / "deteksi.csv", "w", newline="", encoding="utf-8")
    w_det = csv.writer(f_det)
    w_det.writerow(["frame", "waktu", "jenis", "confidence", "luas_mask", "luas_kotak",
                    "x1", "y1", "x2", "y2", "lat", "lon", "kecepatan_kmj", "gambar"])

    video = None
    rata_luas = detect.RataLuas(config.JENDELA_RATA_LUAS_FRAME) if model else None
    terakhir_kirim, terakhir_simpan, terakhir_sampel = {}, 0.0, -1e9
    frame_no, mulai = 0, time.time()
    print(f"🎬 Merekam ke {folder}\n   Ctrl+C untuk berhenti.")

    try:
        while True:
            t_ambil = time.time()
            ret, frame = cap.read()
            if not ret:
                print("🎞️ Sumber selesai.")
                break
            ambil_ms = (time.time() - t_ambil) * 1000
            frame_no += 1
            sekarang = time.time()
            t_rel = sekarang - mulai
            posisi = gps.posisi()
            waktu = gps.waktu()
            p = posisi or {}

            inferensi_ms, deteksi, kotak, annotated = None, [], [], None
            if model is not None:
                t0 = time.time()
                hasil = detect.saring_deteksi(model(frame, imgsz=config.UKURAN_INPUT_MODEL, verbose=False)[0])
                inferensi_ms = (time.time() - t0) * 1000
                deteksi = detect.semua_deteksi(hasil)
                kotak = [b.xyxy[0].tolist() for b in hasil.boxes if float(b.conf[0]) >= conf_min]
                if deteksi:
                    annotated = detect.gambar_roi(hasil.plot())

            # --- simpan gambar deteksi (maks 1 per detik) ---
            nama_gambar = ""
            if deteksi and sekarang - terakhir_simpan >= DETIK_ANTAR_SIMPAN:
                nama_gambar = f"f{frame_no:06d}"
                cv2.imwrite(str(folder / "deteksi" / f"{nama_gambar}_anotasi.jpg"), annotated,
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                cv2.imwrite(str(folder / "deteksi" / f"{nama_gambar}_mentah.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                terakhir_simpan = sekarang
            for d, k in zip(deteksi, kotak):
                w_det.writerow([frame_no, waktu.isoformat(timespec="milliseconds"), d["jenis"],
                                round(d["confidence"], 3),
                                None if d["luas_mask"] is None else round(d["luas_mask"], 3),
                                round(d["luas_kotak"], 3), *[round(v) for v in k],
                                p.get("lat"), p.get("lon"), p.get("kecepatan_kmj"), nama_gambar])

            # --- sampel frame mentah berkala (untuk hitung recall: frame tanpa deteksi juga perlu) ---
            if arg.sampel_detik > 0 and t_rel - terakhir_sampel >= arg.sampel_detik:
                cv2.imwrite(str(folder / "sampel" / f"f{frame_no:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                terakhir_sampel = t_rel

            # --- video mentah (fps ditentukan dari kecepatan loop 20 frame pertama) ---
            if arg.video:
                if video is None and frame_no >= 20:
                    fps = max(1.0, round(frame_no / max(t_rel, 1e-3), 1))
                    tinggi, lebar = frame.shape[:2]
                    video = cv2.VideoWriter(str(folder / "video_mentah.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), fps, (lebar, tinggi))
                    info["video_fps"] = fps
                if video is not None:
                    video.write(frame)

            # --- kirim ke dashboard (sama dengan detect.py) ---
            if pengirim is not None and deteksi and posisi is not None:
                siap = [d for d in deteksi
                        if sekarang - terakhir_kirim.get(d["jenis"], 0) >= config.JEDA_KIRIM_DETIK]
                luas = [rata_luas.rata(d, frame_no) for d in siap]
                if siap:
                    gambar = detect.encode_gambar(annotated)
                    for d, l in zip(siap, luas):
                        pengirim.kirim(detect.buat_payload(d, l, posisi, waktu.strftime(detect.FORMAT_WAKTU), gambar))
                        terakhir_kirim[d["jenis"]] = sekarang
            if rata_luas is not None:
                rata_luas.perbarui(deteksi, frame_no)

            w_frame.writerow([frame_no, waktu.isoformat(timespec="milliseconds"), round(t_rel, 3),
                              p.get("lat"), p.get("lon"), p.get("kecepatan_kmj"), p.get("satelit"),
                              p.get("hdop"), getattr(gps, "status", "simulasi"), round(ambil_ms, 1),
                              None if inferensi_ms is None else round(inferensi_ms, 1), len(deteksi),
                              ";".join(d["jenis"] for d in deteksi), suhu_cpu()])

            if frame_no % 50 == 0:
                f_frame.flush()
                f_det.flush()
                print(f"⏱️  frame {frame_no} | {frame_no / t_rel:.1f} FPS | GPS {getattr(gps, 'status', 'sim')} | "
                      f"{p.get('kecepatan_kmj')} km/j | suhu {suhu_cpu()}")
            if (arg.maks_frame and frame_no >= arg.maks_frame) or (arg.durasi and t_rel >= arg.durasi):
                break
    except KeyboardInterrupt:
        print("🛑 Dihentikan (Ctrl+C).")
    finally:
        durasi = time.time() - mulai
        cap.release()
        if video is not None:
            video.release()
        f_frame.close()
        f_det.close()
        if pengirim is not None:
            sisa = pengirim.tutup(batas_detik=config.TIMEOUT_KIRIM_DETIK + 2)
            info["kirim"] = {"terkirim": pengirim.jumlah["terkirim"], "gagal": pengirim.jumlah["gagal"],
                             "sisa_antrean": sisa}
        info.update({"selesai": datetime.now().isoformat(timespec="seconds"), "frame": frame_no,
                     "durasi_detik": round(durasi, 1), "fps_rata": round(frame_no / max(durasi, 1e-3), 2),
                     "throttled_akhir": throttled()})
        (folder / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"💾 {frame_no} frame, {durasi:.0f} detik, {info['fps_rata']} FPS -> {folder}")
        print(f"   Ringkas: python raspi/olah_lapangan.py \"{folder}\"")


if __name__ == "__main__":
    main()
