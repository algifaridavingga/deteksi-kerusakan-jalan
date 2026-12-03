"""
Deteksi kerusakan jalan dari video/kamera dengan YOLO-seg (model di config.MODEL_PATH, lapisan edge).
Setiap temuan digabung dengan posisi GPS saat frame ditangkap, lalu dikirim ke server dashboard.
"""
import base64
import csv
import os
import sys
import time
import uuid
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

import config
from gps import buat_gps
from kamera import buka_sumber
from pengirim import Pengirim

FORMAT_WAKTU = "%d-%m-%Y %H:%M"   # sama dengan server.py
INTERVAL_LOG_KINERJA = 5          # detik


def load_model():
    try:
        # task wajib ditulis: untuk folder NCNN (dipakai di Raspberry Pi) ultralytics bisa salah menebak
        # tugasnya sebagai deteksi biasa, sehingga koefisien mask terbaca sebagai nomor kelas (mis. kelas 26).
        model = YOLO(config.MODEL_PATH, task="segment")
        print(f"✅ Model berhasil di-load. Kelas: {list(model.names.values())}")
        return model
    except Exception as e:
        print(f"❌ Gagal load model dari {config.MODEL_PATH}: {e}")
        sys.exit(1)


def mirip_marka(hsv, poligon):
    """True kalau mask kemungkinan marka jalan: mayoritas pikselnya putih DAN lebih terang dari
    aspal di sekitarnya. Retak asli lebih gelap dari sekitarnya, jadi retak di aspal terang atau
    frame silau tidak ikut terbuang."""
    if len(poligon) < 3:
        return False
    tinggi, lebar = hsv.shape[:2]
    tepi = 15   # lebar cincin di sekitar mask (piksel)
    x1, y1 = np.maximum(poligon.min(0).astype(int) - tepi, 0)
    x2, y2 = np.minimum(poligon.max(0).astype(int) + tepi + 1, [lebar, tinggi])
    potong = hsv[y1:y2, x1:x2]
    mask = np.zeros(potong.shape[:2], np.uint8)
    cv2.fillPoly(mask, [(poligon - [x1, y1]).astype(np.int32)], 1)
    piksel = potong[mask == 1]
    if len(piksel) == 0:
        return False
    putih = (piksel[:, 2] >= config.MARKA_MIN_KECERAHAN) & (piksel[:, 1] <= config.MARKA_MAKS_SATURASI)
    if putih.mean() < config.MARKA_BATAS_PROPORSI:
        return False
    cincin = cv2.dilate(mask, np.ones((2 * tepi + 1, 2 * tepi + 1), np.uint8)) - mask
    if not cincin.any():
        return True
    kontras = float(piksel[:, 2].mean()) - float(potong[cincin == 1][:, 2].mean())
    return kontras >= config.MARKA_MIN_KONTRAS


def mirip_bahu(hsv, poligon):
    """True kalau mask kemungkinan rumput/tanaman bahu jalan: proporsi piksel hijau >= BAHU_MAKS_HIJAU."""
    if len(poligon) < 3:
        return False
    tinggi, lebar = hsv.shape[:2]
    x1, y1 = np.maximum(poligon.min(0).astype(int), 0)
    x2, y2 = np.minimum(poligon.max(0).astype(int) + 1, [lebar, tinggi])
    potong = hsv[y1:y2, x1:x2]
    if potong.size == 0:
        return False
    mask = np.zeros(potong.shape[:2], np.uint8)
    cv2.fillPoly(mask, [(poligon - [x1, y1]).astype(np.int32)], 1)
    piksel = potong[mask == 1]
    if len(piksel) == 0:
        return False
    hijau = (piksel[:, 0] >= 30) & (piksel[:, 0] <= 90) & (piksel[:, 1] >= 50)
    return hijau.mean() >= config.BAHU_MAKS_HIJAU


def saring_deteksi(results):
    """Buang deteksi di luar area jalan (ROI), yang kemungkinan marka jalan, dan rumput bahu jalan.
    Hasilnya tetap objek Results, jadi gambar anotasi juga ikut tersaring."""
    if len(results.boxes) == 0:
        return results
    hsv = None
    if (config.PAKAI_FILTER_MARKA or config.PAKAI_FILTER_BAHU) and results.masks is not None:
        hsv = cv2.cvtColor(results.orig_img, cv2.COLOR_BGR2HSV)
    simpan = []
    for i, box in enumerate(results.boxes):
        x, y, _, _ = box.xywhn[0].tolist()   # titik tengah kotak (0-1)
        if config.PAKAI_ROI:
            x1, y1, x2, y2 = config.ROI
            if not (x1 <= x <= x2 and y1 <= y <= y2):
                continue
        if hsv is not None and config.PAKAI_FILTER_MARKA and mirip_marka(hsv, results.masks.xy[i]):
            continue
        if hsv is not None and config.PAKAI_FILTER_BAHU and mirip_bahu(hsv, results.masks.xy[i]):
            continue
        simpan.append(i)
    return results[simpan]


def gambar_roi(frame):
    if config.PAKAI_ROI:
        tinggi, lebar = frame.shape[:2]
        x1, y1, x2, y2 = config.ROI
        cv2.rectangle(frame, (int(x1 * lebar), int(y1 * tinggi)),
                      (int(x2 * lebar) - 1, int(y2 * tinggi) - 1), (0, 255, 255), 1)
    return frame


def semua_deteksi(results):
    """Semua deteksi pada satu frame dengan confidence >= CONF_MINIMAL.
    Tiap deteksi berisi jenis, confidence, luas mask segmentasi, dan luas bounding box
    (keduanya dalam % luas frame)."""
    hasil = []
    for i, box in enumerate(results.boxes):
        conf = float(box.conf[0])
        if conf < config.CONF_MINIMAL:
            continue
        _, _, w, h = box.xywhn[0].tolist()   # lebar & tinggi ternormalisasi (0-1)
        # Luas mask = persentase piksel yang benar-benar tersegmentasi sebagai kerusakan
        luas_mask = None
        if results.masks is not None:
            luas_mask = results.masks.data[i].float().mean().item() * 100
        hasil.append({
            "jenis": results.names[int(box.cls[0])],
            "confidence": conf,
            "luas_mask": luas_mask,
            "luas_kotak": w * h * 100,
        })
    return hasil


class RataLuas:
    """Rata-rata luas per jenis kerusakan dalam JENDELA_RATA_LUAS_FRAME frame terakhir.
    Per frame disimpan luas terbesar tiap jenis; frame tanpa jenis itu tidak ikut dihitung,
    jadi kerusakan yang baru muncul tidak ikut terhitung kecil."""

    def __init__(self, jendela):
        self.jendela = jendela
        self.riwayat = {}   # jenis -> [(nomor_frame, luas terbesar di frame itu)]

    def perbarui(self, deteksi, frame_number):
        terbesar = {}
        for d in deteksi:
            terbesar[d["jenis"]] = max(terbesar.get(d["jenis"], 0), luas_deteksi(d))
        for jenis, luas in terbesar.items():
            self.riwayat.setdefault(jenis, []).append((frame_number, luas))
        for jenis in self.riwayat:
            self.riwayat[jenis] = [(f, l) for f, l in self.riwayat[jenis]
                                   if frame_number - f < self.jendela]

    def rata(self, d, frame_number):
        """Rata-rata luas frame sebelumnya (dalam jendela) ditambah luas deteksi ini sendiri."""
        lama = [l for f, l in self.riwayat.get(d["jenis"], [])
                if f != frame_number and frame_number - f < self.jendela]
        nilai = lama + [luas_deteksi(d)]
        return sum(nilai) / len(nilai)


def luas_deteksi(d):
    # Keparahan dihitung dari luas mask; jika model tanpa segmentasi, pakai luas kotak
    return d["luas_mask"] if d["luas_mask"] is not None else d["luas_kotak"]


def encode_gambar(frame):
    """Perkecil lalu ubah ke Base64 agar hemat bandwidth."""
    tinggi, lebar = frame.shape[:2]
    if lebar > config.LEBAR_GAMBAR_KIRIM:
        skala = config.LEBAR_GAMBAR_KIRIM / lebar
        frame = cv2.resize(frame, (config.LEBAR_GAMBAR_KIRIM, int(tinggi * skala)))
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode("utf-8")


def buat_payload(deteksi, luas_rata, posisi, waktu, gambar_b64):
    return {
        "id_edge": uuid.uuid4().hex[:12],
        "waktu": waktu,
        "jenis": deteksi["jenis"],
        "confidence": deteksi["confidence"],
        "luas_persen": round(luas_rata, 2),
        "luas_kotak_persen": round(deteksi["luas_kotak"], 2),
        "lat": posisi["lat"],
        "lon": posisi["lon"],
        "satelit": posisi["satelit"],
        "hdop": posisi["hdop"],
        "sumber_gps": posisi["sumber_gps"],
        "image": gambar_b64,
    }


def suhu_cpu():
    """Suhu CPU Raspberry Pi (derajat C); None di laptop."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read()) / 1000, 1)
    except (OSError, ValueError):
        return None


def catat_kinerja(frame_number, daftar_inferensi, durasi, pengirim, gps):
    """Rata-rata FPS dan waktu inferensi per INTERVAL_LOG_KINERJA detik (bahan Bab 4)."""
    kolom = ["waktu", "frame", "fps", "inferensi_ms", "terkirim", "gagal",
             "sisa_antrean", "status_gps", "kecepatan_kmj", "suhu_cpu"]
    if os.path.exists(config.FILE_LOG_KINERJA):
        with open(config.FILE_LOG_KINERJA, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != kolom:   # log versi lama (kolom lebih sedikit) -> simpan terpisah, mulai file baru
            os.replace(config.FILE_LOG_KINERJA, config.FILE_LOG_KINERJA.replace(".csv", f"_lama_{int(time.time())}.csv"))
    baru = not os.path.exists(config.FILE_LOG_KINERJA)
    fps = len(daftar_inferensi) / durasi
    inferensi_ms = sum(daftar_inferensi) / len(daftar_inferensi)
    with open(config.FILE_LOG_KINERJA, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if baru:
            w.writerow(kolom)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), frame_number,
                    round(fps, 2), round(inferensi_ms, 1), pengirim.jumlah["terkirim"],
                    pengirim.jumlah["gagal"], pengirim.sisa_antrean(),
                    getattr(gps, "status", "simulasi"),
                    (gps.posisi() or {}).get("kecepatan_kmj"), suhu_cpu()])
    print(f"⏱️  {fps:.1f} FPS | inferensi {inferensi_ms:.0f} ms | "
          f"terkirim {pengirim.jumlah['terkirim']} | antrean {pengirim.sisa_antrean()}")


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    model = load_model()
    cap = buka_sumber()   # file video / kamera USB / Camera Module 3 (src/kamera.py)
    gps = buat_gps()
    pengirim = Pengirim()
    rata_luas = RataLuas(config.JENDELA_RATA_LUAS_FRAME)

    terakhir_kirim = {}            # jenis -> waktu kirim terakhir
    frame_number = 0
    daftar_inferensi = []
    mulai_interval = time.time()
    peringatan_gps = 0.0

    print("🚀 Deteksi dimulai. Tekan ESC pada jendela video (atau Ctrl+C) untuk berhenti.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("🎞️ Video selesai.")
                break
            frame_number += 1

            # Posisi & waktu diambil saat frame ditangkap, bukan saat data sampai di server
            posisi = gps.posisi()
            waktu = gps.waktu().strftime(FORMAT_WAKTU)

            t0 = time.time()
            results = saring_deteksi(model(frame, imgsz=config.UKURAN_INPUT_MODEL, verbose=False)[0])
            daftar_inferensi.append((time.time() - t0) * 1000)
            annotated_frame = gambar_roi(results.plot())

            sekarang = time.time()
            deteksi = semua_deteksi(results)
            siap_kirim = [d for d in deteksi
                          if sekarang - terakhir_kirim.get(d["jenis"], 0) >= config.JEDA_KIRIM_DETIK]
            # Rata-rata dihitung sebelum frame ini masuk riwayat, lalu riwayat diperbarui
            luas_kirim = [rata_luas.rata(d, frame_number) for d in siap_kirim]
            rata_luas.perbarui(deteksi, frame_number)
            if siap_kirim and posisi is None:
                if sekarang - peringatan_gps > 5:
                    print(f"📡 Ada temuan, tapi posisi GPS belum valid ({gps.status}). Dilewati.")
                    peringatan_gps = sekarang
            elif siap_kirim:
                gambar = encode_gambar(annotated_frame)
                for d, luas in zip(siap_kirim, luas_kirim):
                    pengirim.kirim(buat_payload(d, luas, posisi, waktu, gambar))
                    terakhir_kirim[d["jenis"]] = sekarang
                    print(f"📤 [Frame {frame_number}] {d['jenis']} ({d['confidence'] * 100:.0f}%)")

            if sekarang - mulai_interval >= INTERVAL_LOG_KINERJA:
                catat_kinerja(frame_number, daftar_inferensi, sekarang - mulai_interval, pengirim, gps)
                daftar_inferensi = []
                mulai_interval = sekarang

            if config.TAMPILKAN_JENDELA:
                cv2.imshow("Deteksi Kerusakan Jalan", annotated_frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    print("🛑 Deteksi dihentikan oleh pengguna.")
                    break
    except KeyboardInterrupt:
        print("🛑 Deteksi dihentikan (Ctrl+C).")

    cap.release()
    cv2.destroyAllWindows()

    sisa = pengirim.tutup(batas_detik=config.TIMEOUT_KIRIM_DETIK + 2)
    if sisa:
        print(f"💾 {sisa} data belum terkirim, tersimpan di {config.FILE_ANTREAN} "
              f"dan akan dikirim ulang saat detect.py dijalankan lagi.")


if __name__ == "__main__":
    main()
