"""
Pembacaan posisi GPS.
- Mode "serial": membaca modul Neo-6M lewat UART (pyserial + pynmea2) di thread terpisah,
  sehingga posisi terbaru selalu siap diambil tepat saat frame kamera ditangkap.
- Mode "simulasi": kendaraan bergerak lurus dengan kecepatan tetap (untuk uji tanpa modul GPS).
"""
import math
import threading
import time
from datetime import datetime, timedelta

import config

METER_PER_DERAJAT = 111_000


class GPSSimulasi:
    def __init__(self):
        self.mulai = time.time()

    def mulai_baca(self):
        pass

    def waktu(self):
        return datetime.now()

    def posisi(self):
        """Posisi dihitung dari waktu berjalan, bukan nomor frame."""
        jarak = (time.time() - self.mulai) * config.GPS_SIM_KECEPATAN_KMJ / 3.6
        arah = math.radians(config.GPS_SIM_ARAH_DERAJAT)
        lat0, lon0 = config.GPS_AWAL
        lat = lat0 + jarak * math.cos(arah) / METER_PER_DERAJAT
        lon = lon0 + jarak * math.sin(arah) / (METER_PER_DERAJAT * math.cos(math.radians(lat0)))
        return {"lat": lat, "lon": lon, "satelit": None, "hdop": None, "sumber_gps": "simulasi",
                "kecepatan_kmj": float(config.GPS_SIM_KECEPATAN_KMJ)}


class GPSSerial:
    def __init__(self):
        self._kunci = threading.Lock()
        self._data = None          # posisi terakhir yang valid
        self._waktu_data = 0.0     # kapan posisi itu diterima
        self._jam_gps = None       # (waktu lokal dari GPS, time.monotonic() saat diterima)
        self._kecepatan = None     # km/jam dari kalimat RMC (bahan uji 30 vs 50 km/jam)
        self.status = "belum terhubung"

    def mulai_baca(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import pynmea2
        import serial

        while True:
            try:
                with serial.Serial(config.GPS_PORT, config.GPS_BAUD, timeout=1) as port:
                    self.status = "terhubung, menunggu fix"
                    while True:
                        baris = port.readline().decode("ascii", errors="ignore").strip()
                        try:
                            if baris.startswith(("$GPGGA", "$GNGGA")):
                                self._olah_gga(pynmea2.parse(baris))
                            elif baris.startswith(("$GPRMC", "$GNRMC")):
                                self._olah_rmc(pynmea2.parse(baris))
                        except (pynmea2.ParseError, ValueError):
                            continue   # satu baris rusak (noise serial), lewati saja
            except Exception as e:  # port lepas / data rusak -> coba sambung lagi
                self.status = f"error: {e}"
                time.sleep(2)

    def _olah_gga(self, msg):
        # gps_qual 0 = belum fix
        if not msg.gps_qual or not msg.latitude:
            return
        satelit = int(msg.num_sats or 0)
        if satelit < config.GPS_MIN_SATELIT:
            return
        with self._kunci:
            self._data = {
                "lat": msg.latitude,
                "lon": msg.longitude,
                "satelit": satelit,
                "hdop": float(msg.horizontal_dil) if msg.horizontal_dil else None,
                "sumber_gps": "neo-6m",
                "kecepatan_kmj": self._kecepatan,
            }
            self._waktu_data = time.time()
            self.status = f"fix ({satelit} satelit)"

    def _olah_rmc(self, msg):
        """Kalimat RMC membawa tanggal + jam UTC dari satelit."""
        if msg.status != "A" or not msg.datestamp or not msg.timestamp:
            return
        utc = datetime.combine(msg.datestamp, msg.timestamp.replace(tzinfo=None))
        with self._kunci:
            if msg.spd_over_grnd is not None:
                self._kecepatan = round(float(msg.spd_over_grnd) * 1.852, 1)   # knot -> km/jam
                if self._data is not None:
                    self._data["kecepatan_kmj"] = self._kecepatan
            self._jam_gps = (utc + timedelta(hours=config.ZONA_WAKTU_JAM), time.monotonic())

    def waktu(self):
        """Waktu lokal menurut GPS (dilanjutkan dengan jam monotonic sejak RMC terakhir).
        Jika GPS belum pernah memberi waktu, pakai jam sistem."""
        with self._kunci:
            if self._jam_gps is None:
                return datetime.now()
            jam, diterima = self._jam_gps
        return jam + timedelta(seconds=time.monotonic() - diterima)

    def posisi(self):
        """Posisi terbaru, atau None jika belum fix / data sudah terlalu lama."""
        with self._kunci:
            if self._data is None or time.time() - self._waktu_data > config.GPS_MAKS_UMUR_DETIK:
                return None
            return dict(self._data)


def buat_gps():
    gps = GPSSerial() if config.GPS_MODE == "serial" else GPSSimulasi()
    gps.mulai_baca()
    return gps
