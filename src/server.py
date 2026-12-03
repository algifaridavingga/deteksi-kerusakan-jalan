"""
Server dashboard (Flask): menerima temuan dari detect.py, menyimpannya ke JSON + Excel,
dan menyajikan dashboard pemantauan.
"""
import base64
import json
import math
import os
import threading
from datetime import datetime, timedelta
from functools import wraps

import pandas as pd
from flask import (Flask, jsonify, redirect, render_template, request,
                   send_file, send_from_directory, session, url_for)

import config

FORMAT_WAKTU = "%d-%m-%Y %H:%M"

app = Flask(__name__, template_folder="templates")
app.secret_key = config.SECRET_KEY

os.makedirs(config.FOLDER_GAMBAR, exist_ok=True)

# Flask melayani request secara paralel; kunci ini mencegah dua upload menulis data bersamaan
kunci_data = threading.Lock()


# ==================== PENYIMPANAN ====================

def muat_database():
    if os.path.exists(config.FILE_JSON):
        try:
            with open(config.FILE_JSON, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            # Jangan sampai file rusak ditimpa kosong: simpan dulu untuk diperiksa/dipulihkan
            cadangan = f"{config.FILE_JSON}.rusak-{datetime.now():%Y%m%d_%H%M%S}"
            os.replace(config.FILE_JSON, cadangan)
            print(f"⚠️ Gagal membaca {config.FILE_JSON}: {e}. File dipindah ke {cadangan}")
    return []


def tulis_atomik(path, tulis):
    """Tulis ke file sementara lalu ganti sekaligus. Jika listrik mati di tengah penulisan,
    file lama tetap utuh (tidak pernah ada file setengah jadi)."""
    sementara = f"{path}.tmp{os.path.splitext(path)[1]}"
    tulis(sementara)
    os.replace(sementara, path)


def simpan_database(data):
    def tulis_json(path):
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
            f.flush()
            os.fsync(f.fileno())
    tulis_atomik(config.FILE_JSON, tulis_json)
    simpan_excel(data)


def simpan_excel(data):
    rows = [{
        "ID": item.get("id"),
        "Waktu Deteksi": item.get("waktu"),
        "Jenis Kerusakan": item.get("jenis"),
        "Confidence (%)": round(item.get("confidence", 0) * 100, 2),
        "Luas Segmentasi (% frame)": item.get("luas_persen"),
        "Luas Bounding Box (% frame)": item.get("luas_kotak_persen"),
        "Tingkat Keparahan": item.get("keparahan"),
        "Latitude": item.get("lat"),
        "Longitude": item.get("lon"),
        "Jumlah Satelit GPS": item.get("satelit"),
    } for item in data]
    try:
        tulis_atomik(config.FILE_EXCEL, lambda path: pd.DataFrame(rows).to_excel(path, index=False))
    except Exception as e:
        print(f"⚠️ Gagal memperbarui file Excel: {e}")


def simpan_gambar(item):
    """Simpan screenshot base64 sebagai file .jpg supaya JSON tetap ringan."""
    image = item.get("image")
    if not image or image.startswith(("http", "/gambar/")):
        return
    if image.startswith("data:"):
        image = image.split(",", 1)[1]
    nama_file = f"{item['id']}.jpg"
    with open(os.path.join(config.FOLDER_GAMBAR, nama_file), "wb") as f:
        f.write(base64.b64decode(image))
    item["image"] = f"/gambar/{nama_file}"


# ==================== LOGIKA TEMUAN ====================

def tentukan_keparahan(item):
    """Tingkat keparahan dari jenis dan luas mask segmentasi (lihat config.py)."""
    if str(item.get("jenis", "")).lower() in config.KELAS_SELALU_RENDAH:
        return "Rendah"
    luas = item.get("luas_persen")
    if luas is None:
        # Data lama belum punya ukuran kotak; pakai aturan lama berbasis confidence
        return "Tinggi" if item.get("confidence", 0) >= 0.8 else "Sedang"
    if luas >= config.BATAS_LUAS_TINGGI:
        return "Tinggi"
    if luas >= config.BATAS_LUAS_SEDANG:
        return "Sedang"
    return "Rendah"


def hitung_jarak_meter(lat1, lon1, lat2, lon2):
    selisih_lat = (lat2 - lat1) * 111000
    selisih_lon = (lon2 - lon1) * 111000 * math.cos(math.radians(lat1))
    return math.sqrt(selisih_lat ** 2 + selisih_lon ** 2)


def cari_duplikat(data_baru):
    """Temuan sejenis dalam radius RADIUS_DUPLIKAT_M dianggap kerusakan yang sama."""
    for data_lama in database_deteksi:
        if data_lama["jenis"] != data_baru["jenis"]:
            continue
        jarak = hitung_jarak_meter(data_baru["lat"], data_baru["lon"], data_lama["lat"], data_lama["lon"])
        if jarak < config.RADIUS_DUPLIKAT_M:
            return data_lama
    return None


def parse_waktu(item):
    try:
        return datetime.strptime(item["waktu"], FORMAT_WAKTU)
    except (KeyError, ValueError):
        return None


# Muat data saat server menyala (sekaligus merapikan data lama)
database_deteksi = muat_database()
for _item in database_deteksi:
    simpan_gambar(_item)
    _item["keparahan"] = tentukan_keparahan(_item)
simpan_database(database_deteksi)


# ==================== LOGIN ====================

def butuh_login(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Unauthorized"}), 401
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("index"))
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if config.AKUN_PENGGUNA.get(username) == password:
            session["user"] = username
            return redirect(url_for("index"))
        return render_template("login.html", error="Username atau Password salah!")
    return render_template("login.html", error=None)


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.route("/")
@butuh_login
def index():
    return render_template("index.html", username=session["user"])


# ==================== API DASHBOARD ====================

@app.route("/api/data")
@butuh_login
def get_data():
    return jsonify(database_deteksi)


@app.route("/api/training")
@butuh_login
def get_training():
    return jsonify([config.INFO_MODEL])


@app.route("/api/statistik")
@butuh_login
def get_statistik():
    sekarang = datetime.now()
    daftar_tanggal = [(sekarang - timedelta(days=i)).date() for i in range(6, -1, -1)]
    jumlah_per_hari = {tanggal: 0 for tanggal in daftar_tanggal}
    hari_ini = minggu_ini = bulan_ini = 0

    for item in database_deteksi:
        waktu = parse_waktu(item)
        if waktu is None:
            continue
        if waktu.date() in jumlah_per_hari:
            jumlah_per_hari[waktu.date()] += 1
        if waktu.date() == sekarang.date():
            hari_ini += 1
        if waktu >= sekarang - timedelta(days=7):
            minggu_ini += 1
        if waktu >= sekarang - timedelta(days=30):
            bulan_ini += 1

    nama_hari = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    return jsonify({
        "hari_ini": hari_ini,
        "minggu_ini": minggu_ini,
        "bulan_ini": bulan_ini,
        "weekly_chart": [
            {"label": f"{nama_hari[t.weekday()]} {t.day}", "count": jumlah_per_hari[t]}
            for t in daftar_tanggal
        ],
    })


@app.route("/gambar/<path:nama_file>")
@butuh_login
def get_gambar(nama_file):
    return send_from_directory(config.FOLDER_GAMBAR, nama_file)


@app.route("/download-excel")
@butuh_login
def download_excel():
    if os.path.exists(config.FILE_EXCEL):
        return send_file(config.FILE_EXCEL, as_attachment=True)
    return jsonify({"error": "File Excel belum tersedia"}), 404


# ==================== TERIMA DATA DARI detect.py ====================

def _angka(nilai, minimal, maksimal):
    """float jika nilai berupa angka dalam rentang, selain itu None."""
    if isinstance(nilai, bool) or not isinstance(nilai, (int, float)):
        return None
    nilai = float(nilai)
    return nilai if math.isfinite(nilai) and minimal <= nilai <= maksimal else None


def validasi_upload(data):
    """Ambil hanya field yang dikenal dan pastikan tipenya benar.
    Mengembalikan (data_bersih, None) atau (None, pesan_error)."""
    if not isinstance(data, dict):
        return None, "Data harus berupa JSON object"
    if data.get("jenis") not in config.KELAS_MODEL:
        return None, f"jenis harus salah satu dari {config.KELAS_MODEL}"

    bersih = {"jenis": data["jenis"]}
    wajib = {"lat": (-90, 90), "lon": (-180, 180), "confidence": (0, 1)}
    for kunci, (lo, hi) in wajib.items():
        bersih[kunci] = _angka(data.get(kunci), lo, hi)
        if bersih[kunci] is None:
            return None, f"{kunci} harus angka antara {lo} dan {hi}"

    opsional = {"luas_persen": (0, 100), "luas_kotak_persen": (0, 100),
                "satelit": (0, 99), "hdop": (0, 99)}
    for kunci, (lo, hi) in opsional.items():
        if data.get(kunci) is not None:
            bersih[kunci] = _angka(data[kunci], lo, hi)

    for kunci in ("id_edge", "waktu", "sumber_gps"):
        if isinstance(data.get(kunci), str):
            bersih[kunci] = data[kunci][:40]

    image = data.get("image")
    if isinstance(image, str) and image:
        if image.startswith("data:"):
            image = image.split(",", 1)[-1]
        try:
            base64.b64decode(image, validate=True)
        except ValueError:
            return None, "image harus Base64 JPEG"
        bersih["image"] = image
    return bersih, None


@app.route("/upload", methods=["POST"])
def upload_data():
    if request.headers.get("X-Token") != config.UPLOAD_TOKEN:
        return jsonify({"error": "Token tidak valid"}), 401

    data_baru, error = validasi_upload(request.get_json(silent=True))
    if error:
        return jsonify({"error": error}), 400

    # Pakai waktu saat frame ditangkap di edge (bisa lebih awal jika data dari antrean offline)
    if parse_waktu(data_baru) is None:
        data_baru["waktu"] = datetime.now().strftime(FORMAT_WAKTU)
    data_baru["keparahan"] = tentukan_keparahan(data_baru)

    with kunci_data:
        # Kiriman ulang dari antrean (mis. balasan server sempat hilang) tidak dicatat dua kali
        id_edge = data_baru.get("id_edge")
        if id_edge and any(item.get("id_edge") == id_edge for item in database_deteksi):
            return jsonify({"status": "duplikat", "total_data": len(database_deteksi)}), 200

        data_lama = cari_duplikat(data_baru)
        if data_lama:
            # Kerusakan yang sama: simpan versi dengan confidence tertinggi
            if data_baru.get("confidence", 0) > data_lama.get("confidence", 0):
                data_baru["id"] = data_lama["id"]
                simpan_gambar(data_baru)
                data_lama.update(data_baru)
        else:
            data_baru["id"] = max((item["id"] for item in database_deteksi), default=0) + 1
            simpan_gambar(data_baru)
            database_deteksi.append(data_baru)

        simpan_database(database_deteksi)
    return jsonify({"status": "success", "total_data": len(database_deteksi)}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.SERVER_PORT, debug=False)
