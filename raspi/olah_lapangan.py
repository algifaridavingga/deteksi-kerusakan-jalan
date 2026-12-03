"""
Olah hasil raspi/rekam_lapangan.py jadi angka Bab 4 (jalankan di laptop setelah folder disalin dari Pi).

    python raspi/olah_lapangan.py hasil_uji/lapangan/<folder>                 # satu skenario
    python raspi/olah_lapangan.py hasil_uji/lapangan/*                        # banding semua skenario
    python raspi/olah_lapangan.py <folder> --acuan titik_acuan.csv            # + error GPS (meter)

Keluaran per folder:
    ringkasan.md        FPS, inferensi, kecepatan, GPS, jarak, deteksi per kelas, temuan unik, suhu
    jalur.geojson       jalur + titik deteksi (buka di geojson.io / QGIS / Google My Maps)
    peta.html           peta jalur + deteksi (Leaflet, butuh internet untuk ubin peta)
    penilaian.csv       DIISI MANUAL untuk precision/recall lapangan (lihat kolom 'petunjuk')
Kalau penilaian.csv sudah diisi, jalankan lagi -> P/R lapangan dihitung dan ditulis ke ringkasan.md.
Banyak folder -> hasil_uji/lapangan/BANDING_SKENARIO.md (mis. 30 vs 50 km/jam).

titik_acuan.csv (untuk error GPS): kolom nama,lat,lon,mulai,selesai
    lat/lon dari Google Maps (klik kanan titik -> salin koordinat), mulai/selesai = detik ke-berapa
    (kolom t_detik di frames.csv) motor DIAM di titik itu. Error = jarak rata-rata posisi GPS saat diam
    ke titik acuan, juga CEP50/CEP95 (sebaran).
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "src"))
import config  # noqa: E402


def jarak_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


def angka(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def persentil(data, q):
    if not data:
        return None
    data = sorted(data)
    k = (len(data) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return data[f] if f == c else data[f] + (data[c] - data[f]) * (k - f)


def baca_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def temuan_unik(deteksi, radius):
    """Kelompokkan deteksi sejenis yang berdekatan (<= radius m) jadi satu temuan, seperti server."""
    temuan = []
    for d in deteksi:
        lat, lon = angka(d["lat"]), angka(d["lon"])
        if lat is None:
            continue
        for t in temuan:
            if t["jenis"] == d["jenis"] and jarak_m(lat, lon, t["lat"], t["lon"]) <= radius:
                t["n"] += 1
                break
        else:
            temuan.append({"jenis": d["jenis"], "lat": lat, "lon": lon, "n": 1})
    return temuan


def buat_penilaian(folder, deteksi_rows):
    """Lembar penilaian manual: tiap gambar deteksi (benar/salah) + tiap sampel (ada kerusakan terlewat?)."""
    path = folder / "penilaian.csv"
    if path.exists():
        return
    baris = []
    per_gambar = {}
    for d in deteksi_rows:
        if d["gambar"]:
            per_gambar.setdefault(d["gambar"], []).append(f"{d['jenis']}({float(d['confidence']):.2f})")
    for g, isi in sorted(per_gambar.items()):
        baris.append({"file": f"deteksi/{g}_anotasi.jpg", "tipe": "deteksi", "isi_model": " ".join(isi),
                      "deteksi_benar": "", "deteksi_salah": "", "kerusakan_terlewat": "",
                      "petunjuk": "hitung kotak BENAR & SALAH; kerusakan nyata tanpa kotak = terlewat"})
    for s in sorted((folder / "sampel").glob("*.jpg")) if (folder / "sampel").exists() else []:
        baris.append({"file": f"sampel/{s.name}", "tipe": "sampel", "isi_model": "",
                      "deteksi_benar": "", "deteksi_salah": "", "kerusakan_terlewat": "",
                      "petunjuk": "frame mentah: isi kerusakan_terlewat = jumlah kerusakan yg terlihat "
                                  "& TIDAK ada di deteksi frame yg sama (cek frames.csv); 0 kalau jalan mulus"})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "tipe", "isi_model", "deteksi_benar", "deteksi_salah",
                                          "kerusakan_terlewat", "petunjuk"])
        w.writeheader()
        w.writerows(baris)


def hitung_pr(folder):
    rows = baca_csv(folder / "penilaian.csv")
    tp = fp = fn = terisi = 0
    for r in rows:
        nilai = [angka(r[k]) for k in ("deteksi_benar", "deteksi_salah", "kerusakan_terlewat")]
        if all(v is None for v in nilai):
            continue
        terisi += 1
        tp += int(nilai[0] or 0)
        fp += int(nilai[1] or 0)
        fn += int(nilai[2] or 0)
    if not terisi:
        return None
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else None
    return {"baris_dinilai": terisi, "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r, "f1": f1}


def error_gps(frames, acuan_path):
    hasil = []
    for a in baca_csv(acuan_path):
        lat0, lon0 = float(a["lat"]), float(a["lon"])
        t1, t2 = float(a["mulai"]), float(a["selesai"])
        titik = [(angka(f["lat"]), angka(f["lon"])) for f in frames
                 if t1 <= float(f["t_detik"]) <= t2 and angka(f["lat"]) is not None]
        if not titik:
            hasil.append({"nama": a["nama"], "n": 0})
            continue
        e = [jarak_m(la, lo, lat0, lon0) for la, lo in titik]
        rlat = statistics.mean(t[0] for t in titik)
        rlon = statistics.mean(t[1] for t in titik)
        hasil.append({"nama": a["nama"], "n": len(titik), "error_rata_m": statistics.mean(e),
                      "error_posisi_rata_m": jarak_m(rlat, rlon, lat0, lon0),
                      "cep50_m": persentil(e, 0.5), "cep95_m": persentil(e, 0.95), "maks_m": max(e)})
    return hasil


def olah(folder, acuan=None):
    info = json.loads((folder / "info.json").read_text(encoding="utf-8")) if (folder / "info.json").exists() else {}
    frames = baca_csv(folder / "frames.csv")
    det = baca_csv(folder / "deteksi.csv")
    if not frames:
        print(f"⚠️  {folder.name}: frames.csv kosong, dilewati")
        return None

    t = [float(f["t_detik"]) for f in frames]
    durasi = t[-1] - t[0] if len(t) > 1 else 0
    inf = [v for v in (angka(f["inferensi_ms"]) for f in frames) if v is not None]
    ambil = [v for v in (angka(f["ambil_ms"]) for f in frames) if v is not None]
    jeda = [b - a for a, b in zip(t, t[1:])]
    gps_ok = [f for f in frames if angka(f["lat"]) is not None]
    kec = [v for v in (angka(f["kecepatan_kmj"]) for f in gps_ok) if v is not None]
    sat = [v for v in (angka(f["satelit"]) for f in gps_ok) if v is not None]
    hdop = [v for v in (angka(f["hdop"]) for f in gps_ok) if v is not None]
    suhu = [v for v in (angka(f["suhu_cpu"]) for f in frames) if v is not None]
    jarak = sum(jarak_m(float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]))
                for a, b in zip(gps_ok, gps_ok[1:]))
    per_kelas = Counter(d["jenis"] for d in det)
    frame_det = sum(1 for f in frames if int(f["n_deteksi"] or 0) > 0)
    unik = temuan_unik(det, config.RADIUS_DUPLIKAT_M)

    r = {
        "skenario": info.get("skenario", folder.name), "folder": folder.name, "model": info.get("model"),
        "imgsz": info.get("imgsz"), "conf": info.get("conf"), "frame": len(frames), "durasi_s": durasi,
        "fps": (len(frames) - 1) / durasi if durasi else None,
        "inferensi_ms_rata": statistics.mean(inf) if inf else None,
        "inferensi_ms_p95": persentil(inf, 0.95), "ambil_ms_rata": statistics.mean(ambil) if ambil else None,
        "jeda_frame_maks_s": max(jeda) if jeda else None,
        "gps_valid_persen": 100 * len(gps_ok) / len(frames), "satelit_rata": statistics.mean(sat) if sat else None,
        "hdop_rata": statistics.mean(hdop) if hdop else None,
        "kecepatan_rata": statistics.mean(kec) if kec else None, "kecepatan_maks": max(kec) if kec else None,
        "jarak_m": jarak, "frame_berdeteksi": frame_det, "deteksi": len(det), "per_kelas": dict(per_kelas),
        "temuan_unik": len(unik), "temuan_unik_per_kelas": dict(Counter(u["jenis"] for u in unik)),
        "suhu_maks": max(suhu) if suhu else None, "throttled_akhir": info.get("throttled_akhir"),
        "kirim": info.get("kirim"),
    }
    # jarak antar frame (m) = seberapa rapat jalan "terlihat" -> makin cepat makin jarang
    if r["fps"] and r["kecepatan_rata"]:
        r["meter_per_frame"] = r["kecepatan_rata"] / 3.6 / r["fps"]
    buat_penilaian(folder, det)
    r["pr"] = hitung_pr(folder)
    if acuan:
        r["error_gps"] = error_gps(frames, Path(acuan))

    tulis_geojson(folder, gps_ok, det)
    tulis_peta(folder, gps_ok, det)
    tulis_ringkasan(folder, r)
    return r


def tulis_geojson(folder, gps_ok, det):
    fitur = []
    if len(gps_ok) > 1:
        fitur.append({"type": "Feature", "properties": {"nama": "jalur"},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[float(f["lon"]), float(f["lat"])] for f in gps_ok]}})
    for d in det:
        if angka(d["lat"]) is None:
            continue
        fitur.append({"type": "Feature",
                      "properties": {"jenis": d["jenis"], "confidence": d["confidence"], "frame": d["frame"]},
                      "geometry": {"type": "Point", "coordinates": [float(d["lon"]), float(d["lat"])]}})
    (folder / "jalur.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": fitur}),
                                          encoding="utf-8")


def tulis_peta(folder, gps_ok, det):
    if not gps_ok:
        return
    jalur = [[float(f["lat"]), float(f["lon"])] for f in gps_ok]
    titik = [[float(d["lat"]), float(d["lon"]), d["jenis"], d["confidence"]] for d in det if angka(d["lat"]) is not None]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Peta {folder.name}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#p{{height:100%;margin:0}}</style></head><body><div id="p"></div><script>
const jalur={json.dumps(jalur)}, titik={json.dumps(titik)};
const warna={{Pothole:"#c0392b",Crack:"#d68910",Patch:"#2e86c1"}};
const m=L.map('p');L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:20}}).addTo(m);
const g=L.polyline(jalur,{{color:'#333',weight:4}}).addTo(m);m.fitBounds(g.getBounds());
titik.forEach(t=>L.circleMarker([t[0],t[1]],{{radius:6,color:warna[t[2]]||'#000',fillOpacity:.8}})
 .bindPopup(t[2]+' '+(+t[3]).toFixed(2)).addTo(m));
</script></body></html>"""
    (folder / "peta.html").write_text(html, encoding="utf-8")


def fmt(v, d=1):
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def tulis_ringkasan(folder, r):
    b = [f"# Ringkasan uji lapangan: {r['skenario']}", "",
         f"Model {r['model']} @ {r['imgsz']} px, conf >= {r['conf']}. Folder `{r['folder']}`.", "",
         "| Parameter | Nilai |", "|---|---|",
         f"| Frame / durasi | {r['frame']} frame / {fmt(r['durasi_s'])} s |",
         f"| FPS rata-rata (seluruh alur) | {fmt(r['fps'], 2)} |",
         f"| Inferensi rata-rata / p95 | {fmt(r['inferensi_ms_rata'])} / {fmt(r['inferensi_ms_p95'])} ms |",
         f"| Ambil frame rata-rata | {fmt(r['ambil_ms_rata'])} ms |",
         f"| Jeda antar frame terlama | {fmt(r['jeda_frame_maks_s'], 2)} s |",
         f"| GPS valid | {fmt(r['gps_valid_persen'])} % frame |",
         f"| Satelit / HDOP rata-rata | {fmt(r['satelit_rata'])} / {fmt(r['hdop_rata'], 2)} |",
         f"| Kecepatan rata-rata / maks | {fmt(r['kecepatan_rata'])} / {fmt(r['kecepatan_maks'])} km/jam |",
         f"| Jarak tempuh (GPS) | {fmt(r['jarak_m'], 0)} m |",
         f"| Jarak jalan antar frame | {fmt(r.get('meter_per_frame'), 2)} m |",
         f"| Frame berdeteksi | {r['frame_berdeteksi']} ({fmt(100 * r['frame_berdeteksi'] / r['frame'])} %) |",
         f"| Deteksi per kelas | {', '.join(f'{k} {v}' for k, v in r['per_kelas'].items()) or '-'} |",
         f"| Temuan unik (radius {config.RADIUS_DUPLIKAT_M:g} m) | {r['temuan_unik']} "
         f"({', '.join(f'{k} {v}' for k, v in r['temuan_unik_per_kelas'].items()) or '-'}) |",
         f"| Suhu CPU maks / throttled | {fmt(r['suhu_maks'])} °C / {r['throttled_akhir'] or '-'} |"]
    if r.get("kirim"):
        k = r["kirim"]
        b.append(f"| Pengiriman ke dashboard | terkirim {k.get('terkirim')}, gagal {k.get('gagal')}, "
                 f"sisa antrean {k.get('sisa_antrean')} (latensi: output/log_deteksi_edge.csv) |")
    b.append("")
    if r["pr"]:
        p = r["pr"]
        b += ["## Precision / recall lapangan (penilaian manual)", "",
              f"{p['baris_dinilai']} gambar dinilai: TP {p['TP']}, FP {p['FP']}, FN {p['FN']} → "
              f"**precision {fmt(100 * p['precision'] if p['precision'] is not None else None)} %**, "
              f"**recall {fmt(100 * p['recall'] if p['recall'] is not None else None)} %**, "
              f"F1 {fmt(100 * p['f1'] if p['f1'] is not None else None)} %", ""]
    else:
        b += ["Precision/recall lapangan: isi `penilaian.csv` lalu jalankan ulang skrip ini.", ""]
    if r.get("error_gps"):
        b += ["## Error GPS terhadap titik acuan (Google Maps)", "",
              "| Titik | n | error rata-rata (m) | error posisi rata-rata (m) | CEP50 | CEP95 | maks |",
              "|---|---|---|---|---|---|---|"]
        for e in r["error_gps"]:
            b.append(f"| {e['nama']} | {e['n']} | {fmt(e.get('error_rata_m'), 2)} | "
                     f"{fmt(e.get('error_posisi_rata_m'), 2)} | {fmt(e.get('cep50_m'), 2)} | "
                     f"{fmt(e.get('cep95_m'), 2)} | {fmt(e.get('maks_m'), 2)} |")
        b.append("")
    b.append("File: jalur.geojson, peta.html, penilaian.csv, deteksi/, sampel/.")
    (folder / "ringkasan.md").write_text("\n".join(b), encoding="utf-8")


def tulis_banding(semua):
    out = AKAR / "hasil_uji" / "lapangan" / "BANDING_SKENARIO.md"
    b = ["# Banding skenario uji lapangan", "",
         "| Skenario | Kecepatan rata (km/j) | FPS | Inferensi (ms) | m/frame | GPS valid % | HDOP | "
         "Jarak (m) | Deteksi | Temuan unik | Precision | Recall |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in semua:
        p = r["pr"] or {}
        b.append(f"| {r['skenario']} | {fmt(r['kecepatan_rata'])} | {fmt(r['fps'], 2)} | "
                 f"{fmt(r['inferensi_ms_rata'])} | {fmt(r.get('meter_per_frame'), 2)} | {fmt(r['gps_valid_persen'])} | "
                 f"{fmt(r['hdop_rata'], 2)} | {fmt(r['jarak_m'], 0)} | {r['deteksi']} | {r['temuan_unik']} | "
                 f"{fmt(100 * p['precision']) if p.get('precision') is not None else '-'} | "
                 f"{fmt(100 * p['recall']) if p.get('recall') is not None else '-'} |")
    b += ["", "m/frame = jarak jalan yang dilewati antar frame terproses; makin besar makin banyak jalan yang tidak "
              "dilihat model (alasan kecepatan memengaruhi tingkat deteksi walau FPS tetap)."]
    out.write_text("\n".join(b), encoding="utf-8")
    print(f"📊 {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="+")
    p.add_argument("--acuan", help="titik_acuan.csv untuk error GPS")
    a = p.parse_args()
    semua = []
    for f in a.folder:
        f = Path(f)
        if f.is_dir() and (f / "frames.csv").exists():
            r = olah(f, a.acuan)
            if r:
                semua.append(r)
                print(f"✅ {f.name}: {r['frame']} frame, {fmt(r['fps'], 2)} FPS, {r['deteksi']} deteksi, "
                      f"{r['temuan_unik']} temuan unik -> {f / 'ringkasan.md'}")
    if len(semua) > 1:
        tulis_banding(semua)


if __name__ == "__main__":
    main()
