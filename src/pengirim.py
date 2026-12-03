"""
Pengiriman temuan dari perangkat edge ke server Flask.
- Berjalan di thread terpisah, jadi proses deteksi tidak tertahan saat jaringan lambat.
- Jika gagal (internet putus / server mati), data disimpan ke antrean file dan dikirim ulang nanti.
- Setiap percobaan kirim dicatat ke log CSV (bahan uji kestabilan pengiriman di Bab 4).
"""
import csv
import json
import os
import queue
import threading
import time
from datetime import datetime

import requests

import config

KOLOM_LOG = ["waktu_log", "id_edge", "waktu_deteksi", "jenis", "confidence", "luas_persen",
             "lat", "lon", "satelit", "status", "latensi_ms", "keterangan"]


class Pengirim:
    def __init__(self):
        self._antrean = queue.Queue()
        self._kunci_file = threading.Lock()
        self.jumlah = {"terkirim": 0, "gagal": 0}
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def kirim(self, payload):
        """Dipanggil dari loop deteksi; langsung kembali tanpa menunggu jaringan."""
        self._antrean.put(payload)

    def sisa_antrean(self):
        return self._antrean.qsize() + self._jumlah_baris_file()

    def tutup(self, batas_detik):
        """Saat program berhenti: tunggu antrean memori terkirim, sisanya disimpan ke file."""
        batas = time.time() + batas_detik
        while self._antrean.qsize() and time.time() < batas:
            time.sleep(0.2)
        while True:
            try:
                self._simpan_ke_file(self._antrean.get_nowait())
            except queue.Empty:
                break
        return self._jumlah_baris_file()

    # ---------- proses di thread pengirim ----------

    def _loop(self):
        coba_ulang_berikut = 0.0
        while True:
            try:
                payload = self._antrean.get(timeout=1)
                if time.time() < coba_ulang_berikut and self._jumlah_baris_file():
                    # Server baru saja gagal dihubungi: langsung simpan, jangan tunggu timeout lagi
                    self._simpan_ke_file(payload)
                    self._log(payload, "antre_offline", "")
                elif not self._post(payload, "terkirim"):
                    self._simpan_ke_file(payload)
                    coba_ulang_berikut = time.time() + config.JEDA_COBA_ULANG_DETIK
            except queue.Empty:
                pass
            if time.time() >= coba_ulang_berikut:
                self._kirim_ulang_file()
                coba_ulang_berikut = time.time() + config.JEDA_COBA_ULANG_DETIK

    def _post(self, payload, status_sukses):
        mulai = time.time()
        try:
            r = requests.post(config.API_URL, json=payload, timeout=config.TIMEOUT_KIRIM_DETIK,
                              headers={"X-Token": config.UPLOAD_TOKEN})
            latensi = round((time.time() - mulai) * 1000)
            if r.status_code == 200:
                self.jumlah["terkirim"] += 1
                self._log(payload, status_sukses, latensi)
                return True
            if r.status_code == 400:
                # Data tidak valid: dikirim ulang pun tetap ditolak, jadi tidak diantrekan
                self._log(payload, "ditolak", latensi, r.text[:100])
                return True
            # 401 (token salah) tetap diantrekan: setelah token diperbaiki, data bisa dikirim ulang
            keterangan = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            latensi = round((time.time() - mulai) * 1000)
            keterangan = type(e).__name__
        self.jumlah["gagal"] += 1
        self._log(payload, "gagal", latensi, keterangan)
        return False

    def _simpan_ke_file(self, payload):
        with self._kunci_file, open(config.FILE_ANTREAN, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def _kirim_ulang_file(self):
        with self._kunci_file:
            if not os.path.exists(config.FILE_ANTREAN):
                return
            with open(config.FILE_ANTREAN, encoding="utf-8") as f:
                daftar = [json.loads(baris) for baris in f if baris.strip()]
            if not daftar:
                return
            sisa = []
            for i, payload in enumerate(daftar):
                if not self._post(payload, "terkirim_ulang"):
                    sisa = daftar[i:]   # server masih tidak bisa dihubungi, berhenti dulu
                    break
            if sisa:
                with open(config.FILE_ANTREAN, "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(p) + "\n" for p in sisa)
            else:
                os.remove(config.FILE_ANTREAN)
        terkirim = len(daftar) - len(sisa)
        if terkirim:
            print(f"🔁 {terkirim} data dari antrean offline berhasil dikirim ulang")

    def _jumlah_baris_file(self):
        try:
            with open(config.FILE_ANTREAN, encoding="utf-8") as f:
                return sum(1 for baris in f if baris.strip())
        except OSError:
            return 0

    def _log(self, payload, status, latensi_ms, keterangan=""):
        baru = not os.path.exists(config.FILE_LOG_DETEKSI)
        with open(config.FILE_LOG_DETEKSI, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(KOLOM_LOG)
            w.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                payload.get("id_edge"), payload.get("waktu"), payload.get("jenis"),
                round(payload.get("confidence", 0), 4), payload.get("luas_persen"),
                payload.get("lat"), payload.get("lon"), payload.get("satelit"),
                status, latensi_ms, keterangan,
            ])
