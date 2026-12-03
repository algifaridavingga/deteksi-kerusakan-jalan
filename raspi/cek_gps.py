"""
Cek modul GPS Neo-6M sebelum uji lapangan + ukur akurasi saat diam.

    python raspi/cek_gps.py                         # tampilkan status tiap detik (Ctrl+C berhenti)
    python raspi/cek_gps.py --mentah                # tampilkan kalimat NMEA mentah (cek kabel/baud)
    python raspi/cek_gps.py --diam 120 --acuan=-7.2575,112.7521 --nama titikA
        -> diam 120 detik di titik A, hitung error terhadap koordinat Google Maps (meter)
    python raspi/cek_gps.py --file contoh.nmea      # uji tanpa modul (baca file NMEA)

Pemasangan Neo-6M ke Pi 4: VCC->5V (pin 2), GND->GND (pin 6), TX modul->GPIO15/RXD (pin 10),
RX modul->GPIO14/TXD (pin 8). Aktifkan UART: sudo raspi-config -> Interface -> Serial Port ->
login shell: NO, hardware serial: YES -> reboot. Port: /dev/serial0, 9600 baud.
Fix pertama (cold start) bisa 1-5 menit di tempat terbuka; LED modul berkedip = sudah fix.
Hasil --diam ditulis ke hasil_uji/gps/akurasi_gps.csv (bahan tabel error GPS Bab 4).
"""
import argparse
import csv
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))
import config  # noqa: E402

try:
    import pynmea2
except ImportError:
    print("pynmea2 belum terpasang: pip install pynmea2 pyserial")
    sys.exit(1)


def jarak_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


class SumberFile:
    """Membaca file NMEA seolah-olah port serial (untuk uji tanpa modul)."""

    def __init__(self, path):
        self.baris = Path(path).read_text(encoding="ascii", errors="ignore").splitlines()
        self.i = 0

    def readline(self):
        if self.i >= len(self.baris):
            raise EOFError
        b = self.baris[self.i]
        self.i += 1
        if b.startswith(("$GPRMC", "$GNRMC")):
            time.sleep(0.05)   # tiru irama 1 Hz secara dipercepat
        return (b + "\r\n").encode()

    def close(self):
        pass


def buka(arg):
    if arg.file:
        return SumberFile(arg.file)
    import serial
    try:
        return serial.Serial(arg.port, arg.baud, timeout=1)
    except Exception as e:
        print(f"❌ Port {arg.port} tidak bisa dibuka: {e}")
        print("   Pi: cek raspi-config (Serial Port), user masuk grup dialout (sudo usermod -aG dialout $USER).")
        print("   Windows: lihat nomor COM di Device Manager, mis. --port COM3")
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=config.GPS_PORT)
    p.add_argument("--baud", type=int, default=config.GPS_BAUD)
    p.add_argument("--file", help="baca dari file NMEA (uji tanpa modul)")
    p.add_argument("--mentah", action="store_true", help="tampilkan kalimat NMEA mentah")
    p.add_argument("--diam", type=float, default=0, help="rekam N detik saat diam lalu hitung sebaran/error")
    p.add_argument("--acuan", help="lat,lon titik acuan Google Maps; tulis pakai = (--acuan=-7.25,112.75) karena lat negatif")
    p.add_argument("--nama", default="titik", help="nama titik acuan")
    arg = p.parse_args()

    port = buka(arg)
    st = {"fix": 0, "sat": 0, "terlihat": 0, "hdop": None, "lat": None, "lon": None, "kmj": None,
          "jam": None, "baris": 0, "rusak": 0}
    titik, mulai, cetak, mulai_fix = [], time.time(), 0.0, None
    print(f"📡 Membaca GPS dari {arg.file or arg.port} @ {arg.baud}. Ctrl+C untuk berhenti.")

    try:
        while True:
            try:
                b = port.readline().decode("ascii", errors="ignore").strip()
            except EOFError:
                break
            if not b:
                if time.time() - mulai > 5 and st["baris"] == 0:
                    print("⚠️  5 detik tanpa data sama sekali -> cek kabel TX modul ke RX Pi, VCC, dan UART aktif.")
                    mulai = time.time() + 1e9
                continue
            st["baris"] += 1
            if arg.mentah:
                print(b)
            if not b.startswith("$"):
                st["rusak"] += 1
                if st["rusak"] == 20 and st["baris"] < 40:
                    print("⚠️  Banyak data acak -> baud salah? Neo-6M bawaan 9600.")
                continue
            try:
                m = pynmea2.parse(b)
            except pynmea2.ParseError:
                st["rusak"] += 1
                continue
            jenis = m.sentence_type
            if jenis == "GGA":
                st["fix"] = int(m.gps_qual or 0)
                st["sat"] = int(m.num_sats or 0)
                st["hdop"] = float(m.horizontal_dil) if m.horizontal_dil else None
                if st["fix"] and m.latitude:
                    st["lat"], st["lon"] = m.latitude, m.longitude
                    if mulai_fix is None:
                        mulai_fix = time.time()
                        print(f"✅ FIX pertama setelah {mulai_fix - mulai:.0f} detik")
                    if arg.diam and st["sat"] >= config.GPS_MIN_SATELIT:
                        titik.append((m.latitude, m.longitude, st["sat"], st["hdop"]))
            elif jenis == "GSV":
                st["terlihat"] = int(m.num_sv_in_view or 0)
            elif jenis == "RMC" and m.status == "A":
                st["kmj"] = round(float(m.spd_over_grnd or 0) * 1.852, 1)
                st["jam"] = m.timestamp

            if not arg.mentah and time.time() - cetak >= 1:
                cetak = time.time()
                pos = f"{st['lat']:.6f}, {st['lon']:.6f}" if st["lat"] is not None else "-"
                print(f"fix {'YA ' if st['fix'] else 'BLM'} | satelit dipakai {st['sat']:2d} / terlihat "
                      f"{st['terlihat']:2d} | HDOP {st['hdop']} | {pos} | {st['kmj']} km/j | UTC {st['jam']}"
                      + (f" | diam {len(titik)} titik" if arg.diam else ""))
            if arg.diam and titik and time.time() - mulai_fix >= arg.diam:
                break
    except KeyboardInterrupt:
        pass
    finally:
        port.close()

    if arg.diam:
        ringkas_diam(titik, arg)


def ringkas_diam(titik, arg):
    if not titik:
        print("❌ Tidak ada posisi valid terekam (belum fix?).")
        return
    lat = statistics.mean(t[0] for t in titik)
    lon = statistics.mean(t[1] for t in titik)
    sebar = sorted(jarak_m(t[0], t[1], lat, lon) for t in titik)
    hasil = {"waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "nama": arg.nama, "n": len(titik),
             "lat_rata": round(lat, 7), "lon_rata": round(lon, 7),
             "satelit_rata": round(statistics.mean(t[2] for t in titik), 1),
             "hdop_rata": round(statistics.mean(t[3] for t in titik if t[3] is not None), 2)
             if any(t[3] is not None for t in titik) else None,
             "sebaran_cep50_m": round(sebar[len(sebar) // 2], 2),
             "sebaran_cep95_m": round(sebar[min(len(sebar) - 1, int(len(sebar) * 0.95))], 2),
             "acuan": arg.acuan or "", "error_rata_m": "", "error_posisi_rata_m": ""}
    if arg.acuan:
        la0, lo0 = (float(v) for v in arg.acuan.split(","))
        e = [jarak_m(t[0], t[1], la0, lo0) for t in titik]
        hasil["error_rata_m"] = round(statistics.mean(e), 2)
        hasil["error_posisi_rata_m"] = round(jarak_m(lat, lon, la0, lo0), 2)
    print("\n== Hasil diam ==")
    for k, v in hasil.items():
        print(f"  {k}: {v}")
    out = AKAR / "hasil_uji" / "gps"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "akurasi_gps.csv"
    baru = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hasil))
        if baru:
            w.writeheader()
        w.writerow(hasil)
    print(f"💾 ditambahkan ke {f}")


if __name__ == "__main__":
    main()
